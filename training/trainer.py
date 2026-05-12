"""
Core training loop with BF16 mixed precision, validation, checkpointing,
and live plotting of loss curves updated every few epochs.

Handles the 3-phase curriculum loss, deep supervision, and periodic
validation.

Reference: Project proposal Sections 5.2, 5.3, 6.4.
"""

import os
import time
import json
import torch
import torch.nn as nn
import numpy as np
from torch.cuda.amp import GradScaler, autocast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


class Trainer:
    """
    Training engine for BraTS segmentation.

    Args:
        model:          MedNeXt2D model.
        criterion:      CurriculumLoss instance.
        optimizer:      PyTorch optimizer.
        scheduler:      LR scheduler with .step() method.
        train_loader:   training DataLoader.
        val_loader:     validation DataLoader (optional).
        device:         torch device.
        max_epochs:     total training epochs.
        output_dir:     directory for checkpoints and logs.
        val_interval:   validate every N epochs (default 10).
        plot_interval:  update plots every N epochs (default 2).
        grad_clip:      max gradient norm (default 1.0).
        use_amp:        enable BF16 mixed precision.
        deep_supervision: whether model returns multi-scale outputs.
        ds_weights:     deep supervision loss weights.
    """

    def __init__(self, model, criterion, optimizer, scheduler,
                 train_loader, val_loader=None, device="cuda",
                 max_epochs=70, output_dir="./checkpoints",
                 val_interval=10, plot_interval=2, grad_clip=1.0,
                 use_amp=True, deep_supervision=False, ds_weights=None):
        self.model = model.to(device)
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.max_epochs = max_epochs
        self.output_dir = output_dir
        self.val_interval = val_interval
        self.plot_interval = plot_interval
        self.grad_clip = grad_clip
        self.use_amp = use_amp
        self.deep_supervision = deep_supervision

        if ds_weights is None:
            ds_weights = [1.0, 0.5, 0.25, 0.125, 0.0625]
        total = sum(ds_weights)
        self.ds_weights = [w / total for w in ds_weights]

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)

        # Mixed precision scaler
        self.scaler = GradScaler(enabled=use_amp)

        # History for logging & plotting
        self.history = {
            "epoch": [],
            "train_loss": [],
            "train_dice": [],
            "train_aux": [],
            "lr": [],
            "phase": [],
            "epoch_time": [],
            "val_epoch": [],
            "val_loss": [],
            "afdbs_alpha": [],
        }

        # Best validation loss for checkpointing
        self.best_val_loss = float("inf")
        self.best_train_loss = float("inf")

    def train_one_epoch(self, epoch):
        """Run one training epoch."""
        self.model.train()
        self.criterion.set_phase(epoch)

        batch_losses = []
        batch_dice = []
        batch_aux = []
        t0 = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            image = batch["image"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.use_amp, dtype=torch.bfloat16):
                outputs = self.model(image)

                if self.deep_supervision and isinstance(outputs, list):
                    total_loss = torch.tensor(0.0, device=self.device)
                    loss_info = {}
                    for i, (out, w) in enumerate(zip(outputs, self.ds_weights)):
                        if out.shape[-2:] != mask.shape[-2:]:
                            out = nn.functional.interpolate(
                                out, size=mask.shape[-2:],
                                mode="bilinear", align_corners=False,
                            )
                        loss_i, info_i = self.criterion(out, mask, epoch=epoch)
                        total_loss = total_loss + w * loss_i
                        if i == 0:
                            loss_info = info_i
                    loss_info["total"] = total_loss.item()
                else:
                    if isinstance(outputs, list):
                        outputs = outputs[0]
                    total_loss, loss_info = self.criterion(outputs, mask, epoch=epoch)

            self.scaler.scale(total_loss).backward()

            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip,
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_losses.append(loss_info["total"])
            batch_dice.append(loss_info.get("dice", 0))
            # Aux loss name depends on phase
            aux_val = loss_info.get("focal",
                      loss_info.get("boundary",
                      loss_info.get("afdbs", 0)))
            batch_aux.append(aux_val)

            # Print batch progress
            if (batch_idx + 1) % max(1, len(self.train_loader) // 5) == 0:
                print(f"    batch {batch_idx+1}/{len(self.train_loader)}"
                      f" | loss={loss_info['total']:.4f}", flush=True)

        # Step LR scheduler
        self.scheduler.step()

        elapsed = time.time() - t0
        avg_loss = np.mean(batch_losses)
        avg_dice = np.mean(batch_dice)
        avg_aux = np.mean(batch_aux)
        lr = self.optimizer.param_groups[0]["lr"]
        phase = self.criterion.current_phase

        # Record history
        self.history["epoch"].append(epoch)
        self.history["train_loss"].append(float(avg_loss))
        self.history["train_dice"].append(float(avg_dice))
        self.history["train_aux"].append(float(avg_aux))
        self.history["lr"].append(float(lr))
        self.history["phase"].append(int(phase))
        self.history["epoch_time"].append(float(elapsed))

        # Record AFDBS alpha if in phase 3
        if phase == 3 and hasattr(self.criterion, "get_afdbs_alphas"):
            self.history["afdbs_alpha"].append(self.criterion.get_afdbs_alphas())

        return avg_loss, phase, elapsed

    @torch.no_grad()
    def validate(self, epoch):
        """Run validation and return average loss."""
        if self.val_loader is None:
            return None

        self.model.eval()
        val_losses = []

        for batch in self.val_loader:
            image = batch["image"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp, dtype=torch.bfloat16):
                outputs = self.model(image)
                if isinstance(outputs, list):
                    outputs = outputs[0]
                loss, _ = self.criterion(outputs, mask, epoch=epoch)

            val_losses.append(loss.item())

        avg_val_loss = float(np.mean(val_losses))
        self.history["val_epoch"].append(epoch)
        self.history["val_loss"].append(avg_val_loss)

        return avg_val_loss

    def save_checkpoint(self, epoch, val_loss=None, is_best=False, tag=None):
        """Save model checkpoint."""
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.scheduler.state_dict()
                if hasattr(self.scheduler, "scheduler")
                else None
            ),
            "val_loss": val_loss,
            "phase": self.criterion.current_phase,
            "history": self.history,
        }

        if hasattr(self.criterion, "get_afdbs_alphas"):
            state["afdbs_alphas"] = self.criterion.get_afdbs_alphas()

        if tag:
            path = os.path.join(self.output_dir, f"checkpoint_{tag}.pth")
        else:
            path = os.path.join(self.output_dir, f"checkpoint_epoch_{epoch:03d}.pth")
        torch.save(state, path)

        if is_best:
            best_path = os.path.join(self.output_dir, "best_model.pth")
            torch.save(state, best_path)

        # Also save latest always
        latest_path = os.path.join(self.output_dir, "latest.pth")
        torch.save(state, latest_path)

    def save_history(self):
        """Save training history to JSON."""
        path = os.path.join(self.output_dir, "training_log.json")
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)

    # ── Plotting ────────────────────────────────────────────────────────

    def plot_training_curves(self):
        """Generate and save training plots (called every plot_interval)."""
        plot_dir = os.path.join(self.output_dir, "plots")

        epochs = self.history["epoch"]
        if len(epochs) < 2:
            return

        # ─── Figure 1: Loss + Phase ─────────────────────────────────
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Top-left: Total loss
        ax = axes[0, 0]
        ax.plot(epochs, self.history["train_loss"], "b-", lw=2,
                label="Train Loss", alpha=0.8)
        if self.history["val_epoch"]:
            ax.plot(self.history["val_epoch"], self.history["val_loss"],
                    "ro-", ms=5, lw=1.5, label="Val Loss")

        # Phase shading
        phase_colors = {1: "#3498db", 2: "#e67e22", 3: "#e74c3c"}
        phase_names = {1: "Dice+Focal", 2: "Dice+Boundary", 3: "Dice+AFDBS"}
        for i in range(len(epochs)):
            if i == 0 or self.history["phase"][i] != self.history["phase"][i-1]:
                end = epochs[-1]
                for j in range(i+1, len(epochs)):
                    if self.history["phase"][j] != self.history["phase"][i]:
                        end = epochs[j]
                        break
                p = self.history["phase"][i]
                ax.axvspan(epochs[i], end, alpha=0.08,
                           color=phase_colors.get(p, "gray"))

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss", fontweight="bold")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        # Top-right: Dice component
        ax = axes[0, 1]
        ax.plot(epochs, self.history["train_dice"], "g-", lw=2,
                label="Dice Loss", alpha=0.8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Dice Loss")
        ax.set_title("Dice Component", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.3)

        # Bottom-left: Auxiliary loss
        ax = axes[1, 0]
        ax.plot(epochs, self.history["train_aux"], "m-", lw=2,
                label="Aux Loss", alpha=0.8)
        # Mark phase transitions
        for i in range(1, len(epochs)):
            if self.history["phase"][i] != self.history["phase"][i-1]:
                p = self.history["phase"][i]
                ax.axvline(epochs[i], color="gray", ls="--", alpha=0.6)
                ax.text(epochs[i], ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 0,
                        f"→ Phase {p}", fontsize=8, ha="left", color="gray")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Auxiliary Loss")
        ax.set_title("Phase-Specific Auxiliary Loss", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.3)

        # Bottom-right: Learning rate
        ax = axes[1, 1]
        ax.plot(epochs, self.history["lr"], "darkorange", lw=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule", fontweight="bold")
        ax.grid(alpha=0.3)
        ax.ticklabel_format(axis="y", style="scientific", scilimits=(-3, -3))

        plt.suptitle(f"Training Progress — Epoch {epochs[-1]}",
                     fontsize=15, fontweight="bold", y=1.01)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "training_curves.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

        # ─── Figure 2: Epoch timing ────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(epochs, self.history["epoch_time"], color="#2ecc71", alpha=0.7)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Time (seconds)")
        ax.set_title("Epoch Duration", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "epoch_timing.png"),
                    dpi=100, bbox_inches="tight")
        plt.close()

        # ─── Figure 3: AFDBS alpha evolution (if available) ────────
        if self.history["afdbs_alpha"]:
            fig, ax = plt.subplots(figsize=(8, 4))
            alphas = np.array(self.history["afdbs_alpha"])
            if alphas.ndim == 2:
                for c, name in enumerate(["WT", "TC", "ET"]):
                    if c < alphas.shape[1]:
                        ax.plot(alphas[:, c], "o-", ms=4, label=f"α_{name}")
            else:
                ax.plot(alphas, "o-", ms=4, label="α")
            ax.set_xlabel("Phase 3 Epoch")
            ax.set_ylabel("Learned α")
            ax.set_title("AFDBS Threshold Evolution", fontweight="bold")
            ax.set_ylim(0, 1)
            ax.legend()
            ax.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, "afdbs_alpha.png"),
                        dpi=150, bbox_inches="tight")
            plt.close()

    # ── Main training loop ──────────────────────────────────────────────

    def train(self):
        """Full training loop with logging and live plots."""
        n_params = sum(p.numel() for p in self.model.parameters()) / 1e6
        print("=" * 60)
        print(f"  BraTS Training — {self.max_epochs} epochs")
        print(f"  Model params: {n_params:.1f}M")
        print(f"  Phase schedule: {self.criterion.phase_epochs}")
        print(f"  Device: {self.device} | AMP: {self.use_amp}")
        print(f"  Train batches: {len(self.train_loader)}")
        if self.val_loader:
            print(f"  Val batches: {len(self.val_loader)}")
        print(f"  Output: {self.output_dir}")
        print("=" * 60)
        print(flush=True)

        for epoch in range(self.max_epochs):
            # ── Train ────────────────────────────────────────────────
            avg_loss, phase, elapsed = self.train_one_epoch(epoch)

            # ── Print progress ───────────────────────────────────────
            lr = self.optimizer.param_groups[0]["lr"]
            msg = (f"Epoch {epoch:3d}/{self.max_epochs} | "
                   f"Phase {phase} | "
                   f"Loss: {avg_loss:.4f} | "
                   f"LR: {lr:.6f} | "
                   f"Time: {elapsed:.1f}s")

            # ── Validate ─────────────────────────────────────────────
            val_loss = None
            if self.val_loader and (epoch + 1) % self.val_interval == 0:
                val_loss = self.validate(epoch)
                msg += f" | Val: {val_loss:.4f}"

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(epoch, val_loss, is_best=True)
                    msg += " ★"

            print(msg, flush=True)

            # ── Phase transition checkpoint ──────────────────────────
            if epoch in self.criterion.phase_epochs:
                new_phase = self.criterion.get_phase(epoch)
                self.save_checkpoint(epoch, val_loss, tag=f"phase{new_phase}_start")
                print(f"  → Phase transition to Phase {new_phase} — checkpoint saved")

            # ── Save plots every plot_interval epochs ────────────────
            if (epoch + 1) % self.plot_interval == 0 or epoch == self.max_epochs - 1:
                self.plot_training_curves()
                self.save_history()

            # ── Save best train loss (for no-val scenarios) ──────────
            if avg_loss < self.best_train_loss:
                self.best_train_loss = avg_loss

        # ── Final saves ──────────────────────────────────────────────
        self.save_checkpoint(self.max_epochs - 1, val_loss, tag="final")
        self.save_history()
        self.plot_training_curves()

        print()
        print("=" * 60)
        print(f"  Training complete!")
        print(f"  Best train loss: {self.best_train_loss:.4f}")
        if self.val_loader:
            print(f"  Best val loss:   {self.best_val_loss:.4f}")
        print(f"  Plots saved to: {os.path.join(self.output_dir, 'plots')}")
        print("=" * 60)
