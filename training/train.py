"""
Entry point for training a single strategy. Parses a config YAML, builds
dataset + model + loss + trainer, and runs.

Usage:
    python -m training.train --config configs/strategy_2d.yaml
    python -m training.train --config configs/strategy_2d.yaml --device cpu
"""

import argparse
import yaml
import sys
import torch
from torch.utils.data import DataLoader, Subset

from data.dataset import BraTSDataset
from data.augmentations import BraTSAugmentation
from models.input_strategies import build_model_for_strategy
from losses.curriculum import CurriculumLoss
from training.trainer import Trainer
from training.scheduler import PolyLRWithWarmup, CosineAnnealingWithWarmup
from utils.seed import set_seed


def load_config(config_path):
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_dataloaders(cfg):
    """Build train and validation dataloaders from config."""
    data_cfg = cfg["data"]
    data_dir = data_cfg["data_dir"]

    print(f"Loading dataset from: {data_dir}")
    print(f"Strategy: {cfg['strategy']}")

    # Training augmentation
    train_aug = BraTSAugmentation(is_train=True)

    # Full dataset (no augmentation to do the split properly)
    full_dataset = BraTSDataset(
        data_dir=data_dir,
        strategy=cfg["strategy"],
        apply_clahe=data_cfg.get("apply_clahe", True),
        transform=None,
    )
    total = len(full_dataset)
    print(f"Total samples: {total}")

    # Train/val split by volume IDs
    vol_ids = full_dataset.get_volume_ids()
    val_ratio = data_cfg.get("val_ratio", 0.2)
    n_val_vols = max(1, int(len(vol_ids) * val_ratio))
    n_train_vols = len(vol_ids) - n_val_vols

    # Deterministic split
    gen = torch.Generator().manual_seed(cfg.get("seed", 42))
    perm = torch.randperm(len(vol_ids), generator=gen).tolist()
    train_vol_ids = sorted([vol_ids[i] for i in perm[:n_train_vols]])
    val_vol_ids = sorted([vol_ids[i] for i in perm[n_train_vols:]])

    print(f"Train volumes: {len(train_vol_ids)} | Val volumes: {len(val_vol_ids)}")

    # Build separate datasets (train with augmentation)
    train_dataset = BraTSDataset(
        data_dir=data_dir,
        volume_ids=train_vol_ids,
        strategy=cfg["strategy"],
        apply_clahe=data_cfg.get("apply_clahe", True),
        transform=train_aug,
    )
    val_dataset = BraTSDataset(
        data_dir=data_dir,
        volume_ids=val_vol_ids,
        strategy=cfg["strategy"],
        apply_clahe=data_cfg.get("apply_clahe", True),
        transform=None,  # No augmentation for validation
    )

    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    # Limit dataset size for fast testing if requested
    max_train = data_cfg.get("max_train_samples", None)
    max_val = data_cfg.get("max_val_samples", None)

    if max_train and max_train < len(train_dataset):
        indices = torch.randperm(len(train_dataset), generator=gen)[:max_train].tolist()
        train_dataset = Subset(train_dataset, indices)
        print(f"  → Limited train to {max_train} samples")

    if max_val and max_val < len(val_dataset):
        indices = torch.randperm(len(val_dataset), generator=gen)[:max_val].tolist()
        val_dataset = Subset(val_dataset, indices)
        print(f"  → Limited val to {max_val} samples")

    bs = data_cfg.get("batch_size", 8)
    nw = data_cfg.get("num_workers", 4)

    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        pin_memory=True,
        drop_last=True,
        persistent_workers=nw > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
        persistent_workers=nw > 0,
    )

    return train_loader, val_loader


def build_model(cfg):
    """Build MedNeXt2D model from config."""
    model_cfg = cfg["model"]
    model = build_model_for_strategy(
        strategy_name=cfg["strategy"],
        n_classes=model_cfg.get("n_classes", 3),
        model_id=model_cfg.get("size", "B"),
        kernel_size=model_cfg.get("kernel_size", 3),
        ds=model_cfg.get("deep_supervision", True),
    )
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: MedNeXt-{model_cfg.get('size', 'B')} | {n_params:.1f}M params")
    return model


def build_criterion(cfg):
    """Build curriculum loss from config."""
    loss_cfg = cfg.get("loss", {})
    return CurriculumLoss(
        phase_epochs=tuple(loss_cfg.get("phase_epochs", [40, 60])),
        dice_weight=loss_cfg.get("dice_weight", 1.0),
        aux_weight=loss_cfg.get("aux_weight", 1.0),
        fdbs_kwargs=loss_cfg.get("fdbs", {}),
    )


def build_optimizer_and_scheduler(model, criterion, cfg):
    """Build optimizer and LR scheduler from config."""
    opt_cfg = cfg.get("optimizer", {})
    sched_cfg = cfg.get("scheduler", {})

    # Include AFDBS α in optimizer params so it gets updated
    params = list(model.parameters()) + list(criterion.parameters())

    optimizer = torch.optim.AdamW(
        params,
        lr=opt_cfg.get("lr", 1e-3),
        weight_decay=opt_cfg.get("weight_decay", 1e-4),
    )

    max_epochs = cfg.get("max_epochs", 70)
    sched_type = sched_cfg.get("type", "poly")

    if sched_type == "poly":
        scheduler = PolyLRWithWarmup(
            optimizer, max_epochs=max_epochs,
            warmup_epochs=sched_cfg.get("warmup_epochs", 5),
            exponent=sched_cfg.get("exponent", 0.9),
        )
    elif sched_type == "cosine":
        scheduler = CosineAnnealingWithWarmup(
            optimizer, max_epochs=max_epochs,
            warmup_epochs=sched_cfg.get("warmup_epochs", 5),
        )
    else:
        raise ValueError(f"Unknown scheduler type: {sched_type}")

    return optimizer, scheduler


def main():
    parser = argparse.ArgumentParser(description="Train BraTS segmentation")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (auto-detect if not specified)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))

    # Auto-detect device
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print()
    print("=" * 60)
    print(f"  Config: {args.config}")
    print(f"  Strategy: {cfg['strategy']}")
    print(f"  Device: {device}")
    print(f"  Max epochs: {cfg.get('max_epochs', 70)}")
    print("=" * 60)
    print()

    # Build components
    train_loader, val_loader = build_dataloaders(cfg)
    model = build_model(cfg)
    criterion = build_criterion(cfg)
    optimizer, scheduler = build_optimizer_and_scheduler(model, criterion, cfg)

    # Create trainer and run
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        max_epochs=cfg.get("max_epochs", 70),
        output_dir=cfg.get("output_dir", "./checkpoints"),
        val_interval=cfg.get("val_interval", 10),
        plot_interval=cfg.get("plot_interval", 2),
        grad_clip=cfg.get("grad_clip", 1.0),
        use_amp=cfg.get("use_amp", True) and device != "cpu",
        deep_supervision=cfg["model"].get("deep_supervision", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()
