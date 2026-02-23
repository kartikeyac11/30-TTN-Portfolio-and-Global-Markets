from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class QPINNPlotter:
    """Generate training diagnostics and TTN vs QPINN comparison figures."""

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_training_curves(
        self,
        history: Dict[str, List[float]],
        market: str,
        temperature: float,
    ) -> str:
        x_pre = np.arange(1, len(history.get("pretrain_loss", [])) + 1)
        x_train = np.arange(1, len(history.get("free_energy", [])) + 1)

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(f"QPINN Training Diagnostics | {market} | T={temperature}", fontsize=14, fontweight="bold")

        ax = axes[0, 0]
        if len(x_pre) > 0:
            ax.plot(x_pre, history["pretrain_loss"], color="#1f77b4", linewidth=2)
        ax.set_title("TTN Initialization Loss")
        ax.set_xlabel("Pretrain Step")
        ax.set_ylabel("MSE")
        ax.grid(alpha=0.3)

        ax = axes[0, 1]
        if len(x_train) > 0:
            ax.plot(x_train, history["free_energy"], label="Free Energy", color="#d62728", linewidth=2)
            ax.plot(x_train, history["energy"], label="Energy", color="#2ca02c", linewidth=1.8)
            ax.plot(x_train, history["entropy"], label="Entropy", color="#9467bd", linewidth=1.8)
            ax.legend(frameon=False)
        ax.set_title("Thermodynamic Terms")
        ax.set_xlabel("Natural Gradient Step")
        ax.set_ylabel("Value")
        ax.grid(alpha=0.3)

        ax = axes[1, 0]
        if len(x_train) > 0:
            ax.plot(x_train, history["grad_norm"], label="Gradient Norm", color="#ff7f0e", linewidth=2)
            ax.plot(x_train, history["step_norm"], label="Step Norm", color="#17becf", linewidth=2)
            ax.legend(frameon=False)
        ax.set_title("Optimization Magnitudes")
        ax.set_xlabel("Natural Gradient Step")
        ax.set_ylabel("Norm")
        ax.grid(alpha=0.3)

        ax = axes[1, 1]
        if len(x_train) > 0:
            ax.plot(x_train, history["metric_condition"], color="#8c564b", linewidth=2)
            ax.set_yscale("log")
        ax.set_title("Kahler Metric Condition Number")
        ax.set_xlabel("Natural Gradient Step")
        ax.set_ylabel("Condition Number (log scale)")
        ax.grid(alpha=0.3)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path = self.output_dir / "qpinn_training_curves.png"
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)

    def plot_ttn_vs_qpinn(self, F_ttn: float, F_qpinn: float, market: str, temperature: float) -> str:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        values = [F_ttn, F_qpinn]
        labels = ["TTN", "QPINN"]
        colors = ["#4c78a8", "#f58518"]

        bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=1.0)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:.6f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=10,
                fontweight="bold",
            )

        improvement = F_ttn - F_qpinn
        ax.set_title(f"Free Energy Comparison | {market} | T={temperature}", fontsize=13, fontweight="bold")
        ax.set_ylabel("Free Energy")
        ax.grid(axis="y", alpha=0.25)
        ax.text(
            0.02,
            0.95,
            f"Improvement (F_TTN - F_QPINN): {improvement:.6f}",
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "#bbbbbb"},
        )

        fig.tight_layout()
        out_path = self.output_dir / "qpinn_vs_ttn_free_energy.png"
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)
