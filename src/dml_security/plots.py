from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


COLORS = {
    "Centralized SGD": "#111827",
    "D-PSGD (ring)": "#2563EB",
    "D-PSGD (exponential)": "#0D9488",
    "D-PSGD (complete)": "#7C3AED",
    "SGP (directed)": "#EA580C",
    "D-PSGD + Byzantine": "#DC2626",
    "Robust D-PSGD + Byzantine": "#16A34A",
}


def _style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 220, "font.size": 10})


def plot_metric(
    curves: pd.DataFrame,
    metric: str,
    ylabel: str,
    output: Path,
    *,
    log_scale: bool = False,
) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sns.lineplot(
        data=curves,
        x="iteration",
        y=metric,
        hue="algorithm",
        palette=COLORS,
        errorbar=("ci", 95),
        ax=ax,
    )
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    if log_scale:
        ax.set_yscale("log")
    ax.legend(frameon=True, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def create_all_plots(curves: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = curves[~curves["algorithm"].str.contains("Byzantine")]
    security_names = [
        "D-PSGD (complete)",
        "D-PSGD + Byzantine",
        "Robust D-PSGD + Byzantine",
    ]
    security = curves[curves["algorithm"].isin(security_names)]
    plot_metric(baseline, "test_loss", "Global test loss", output_dir / "convergence_loss.png")
    plot_metric(baseline, "test_accuracy", "Global test accuracy", output_dir / "accuracy.png")
    plot_metric(baseline, "consensus_error", "RMS consensus error", output_dir / "consensus_error.png")
    plot_metric(
        security,
        "test_loss",
        "Global test loss (log scale)",
        output_dir / "security_loss.png",
        log_scale=True,
    )
    plot_metric(
        security,
        "test_accuracy",
        "Global test accuracy",
        output_dir / "security_accuracy.png",
    )
    positive_consensus = security[security["consensus_error"] > 0]
    plot_metric(
        positive_consensus,
        "consensus_error",
        "RMS consensus error (log scale)",
        output_dir / "security_consensus_error.png",
        log_scale=True,
    )


def create_ablation_plots(
    heterogeneity: pd.DataFrame,
    attacks: pd.DataFrame,
    real_curves: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    sns.lineplot(
        data=heterogeneity,
        x="heterogeneity",
        y="test_accuracy",
        hue="algorithm",
        marker="o",
        palette=COLORS,
        errorbar=("ci", 95),
        ax=axes[0],
    )
    sns.lineplot(
        data=heterogeneity,
        x="heterogeneity",
        y="consensus_error",
        hue="algorithm",
        marker="o",
        palette=COLORS,
        errorbar=("ci", 95),
        ax=axes[1],
    )
    axes[0].set(xlabel="Non-IID strength", ylabel="Final test accuracy")
    axes[1].set(xlabel="Non-IID strength", ylabel="RMS consensus error")
    axes[0].legend(fontsize=7)
    axes[1].legend([], [], frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "heterogeneity_ablation.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    attack_plot = attacks.copy()
    overflow = ~np.isfinite(attack_plot["test_loss"])
    finite_max = attack_plot.loc[~overflow, "test_loss"].max()
    attack_plot.loc[overflow, "test_loss"] = finite_max * 10.0
    sns.lineplot(
        data=attack_plot,
        x="byzantine_fraction",
        y="test_accuracy",
        hue="algorithm",
        marker="o",
        errorbar=("ci", 95),
        ax=axes[0],
    )
    sns.lineplot(
        data=attack_plot,
        x="byzantine_fraction",
        y="test_loss",
        hue="algorithm",
        marker="o",
        errorbar=("ci", 95),
        ax=axes[1],
    )
    axes[0].set(xlabel="Byzantine fraction", ylabel="Final test accuracy")
    axes[1].set(xlabel="Byzantine fraction", ylabel="Final test loss", yscale="log")
    axes[0].legend(fontsize=7)
    axes[1].legend([], [], frameon=False)
    if overflow.any():
        overflow_x = attack_plot.loc[overflow, "byzantine_fraction"].mean()
        axes[1].annotate(
            "numeric overflow",
            xy=(overflow_x, finite_max * 10.0),
            xytext=(-55, -20),
            textcoords="offset points",
            arrowprops={"arrowstyle": "->", "color": "#4B5563"},
            fontsize=7,
        )
    fig.tight_layout()
    fig.savefig(output_dir / "byzantine_ablation.png", bbox_inches="tight")
    plt.close(fig)

    plot_metric(
        real_curves,
        "test_accuracy",
        "Breast-cancer test accuracy",
        output_dir / "real_data_accuracy.png",
    )
