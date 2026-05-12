"""
Logs loss curves, per-phase transitions, and validation metrics per
epoch. Saves to JSON for plotting.
"""

import os
import json
from collections import defaultdict


class TrainingLogger:
    """
    Simple JSON-based training logger.

    Logs epoch-level metrics (loss, LR, phase, timing) and validation
    results. Can be loaded later for plotting.

    Args:
        output_dir: directory to save log files.
    """

    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.history = defaultdict(list)

    def log_epoch(self, epoch, loss, lr, phase, elapsed):
        """Log training metrics for one epoch."""
        self.history["epoch"].append(epoch)
        self.history["train_loss"].append(loss)
        self.history["lr"].append(lr)
        self.history["phase"].append(phase)
        self.history["epoch_time"].append(elapsed)

    def log_validation(self, epoch, val_loss, metrics=None):
        """Log validation results."""
        self.history["val_epoch"].append(epoch)
        self.history["val_loss"].append(val_loss)
        if metrics:
            for key, val in metrics.items():
                self.history[f"val_{key}"].append(val)

    def log_custom(self, key, value):
        """Log any custom metric."""
        self.history[key].append(value)

    def save(self, filename="training_log.json"):
        """Save full history to JSON."""
        path = os.path.join(self.output_dir, filename)
        with open(path, "w") as f:
            json.dump(dict(self.history), f, indent=2)

    def load(self, filename="training_log.json"):
        """Load history from JSON."""
        path = os.path.join(self.output_dir, filename)
        with open(path, "r") as f:
            self.history = defaultdict(list, json.load(f))

    def get_history(self):
        """Return history as a regular dict."""
        return dict(self.history)
