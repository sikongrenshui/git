from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .algorithms import run_centralized_sgd, run_dpsgd, run_sgp
from .data import make_breast_cancer_federated, make_federated_binary_data
from .topology import complete_mixing, directed_push_matrix, exponential_mixing, ring_mixing


def _common(config: dict, seed: int) -> dict:
    return {
        "iterations": config["iterations"],
        "batch_size": config["batch_size"],
        "learning_rate": config["learning_rate"],
        "lr_decay": config["lr_decay"],
        "eval_every": config["eval_every"],
        "seed": seed,
    }


def run_experiment_suite(config: dict) -> pd.DataFrame:
    all_histories: list[dict] = []
    for seed in config["seeds"]:
        dataset = make_federated_binary_data(
            seed=seed,
            n_nodes=config["n_nodes"],
            samples_per_node=config["samples_per_node"],
            test_samples_per_node=config["test_samples_per_node"],
            n_features=config["n_features"],
            heterogeneity=config["heterogeneity"],
            label_noise=config["label_noise"],
        )
        common = _common(config, seed)
        histories = [run_centralized_sgd(dataset, **common)]
        for name, matrix in [
            ("D-PSGD (ring)", ring_mixing(config["n_nodes"])),
            ("D-PSGD (exponential)", exponential_mixing(config["n_nodes"])),
            ("D-PSGD (complete)", complete_mixing(config["n_nodes"])),
        ]:
            histories.append(
                run_dpsgd(dataset, matrix, algorithm_name=name, **common)
            )
        histories.append(
            run_sgp(dataset, directed_push_matrix(config["n_nodes"]), **common)
        )
        histories.append(
            run_dpsgd(
                dataset,
                complete_mixing(config["n_nodes"]),
                algorithm_name="D-PSGD + Byzantine",
                n_byzantine=config["n_byzantine"],
                attack_scale=config["attack_scale"],
                **common,
            )
        )
        histories.append(
            run_dpsgd(
                dataset,
                complete_mixing(config["n_nodes"]),
                algorithm_name="Robust D-PSGD + Byzantine",
                n_byzantine=config["n_byzantine"],
                attack_scale=config["attack_scale"],
                robust=True,
                **common,
            )
        )
        for history in histories:
            for row in history:
                row["seed"] = seed
                row["heterogeneity"] = config["heterogeneity"]
                row["n_byzantine"] = config["n_byzantine"] if "Byzantine" in str(row["algorithm"]) else 0
                all_histories.append(row)
    return pd.DataFrame(all_histories)


def summarize(curves: pd.DataFrame) -> pd.DataFrame:
    final_iteration = curves["iteration"].max()
    final = curves[curves["iteration"] == final_iteration]
    return (
        final.groupby("algorithm", as_index=False)
        .agg(
            test_loss_mean=("test_loss", "mean"),
            test_loss_std=("test_loss", "std"),
            test_accuracy_mean=("test_accuracy", "mean"),
            test_accuracy_std=("test_accuracy", "std"),
            consensus_error_mean=("consensus_error", "mean"),
            consensus_error_std=("consensus_error", "std"),
            spectral_gap=("spectral_gap", "mean"),
            seeds=("seed", "nunique"),
        )
        .sort_values("test_accuracy_mean", ascending=False)
    )


def save_results(curves: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    curves_path = output_dir / "curves.csv"
    summary_path = output_dir / "summary.csv"
    curves.to_csv(curves_path, index=False)
    summarize(curves).to_csv(summary_path, index=False)
    return curves_path, summary_path


def run_heterogeneity_ablation(config: dict) -> pd.DataFrame:
    """Compare sparse/dense decentralized mixing as non-IID strength grows."""
    rows: list[dict] = []
    seeds = config["ablation_seeds"]
    for heterogeneity in config["heterogeneity_values"]:
        for seed in seeds:
            dataset = make_federated_binary_data(
                seed=seed,
                n_nodes=config["n_nodes"],
                samples_per_node=config["samples_per_node"],
                test_samples_per_node=config["test_samples_per_node"],
                n_features=config["n_features"],
                heterogeneity=heterogeneity,
                label_noise=config["label_noise"],
            )
            common = _common(config, seed)
            for name, matrix in [
                ("D-PSGD (ring)", ring_mixing(config["n_nodes"])),
                ("D-PSGD (exponential)", exponential_mixing(config["n_nodes"])),
                ("D-PSGD (complete)", complete_mixing(config["n_nodes"])),
            ]:
                history = run_dpsgd(
                    dataset, matrix, algorithm_name=name, **common
                )
                final = history[-1] | {
                    "seed": seed,
                    "heterogeneity": heterogeneity,
                }
                rows.append(final)
    return pd.DataFrame(rows)


def run_attack_ablation(config: dict) -> pd.DataFrame:
    """Measure breakdown and clean-data cost across Byzantine fractions."""
    rows: list[dict] = []
    matrix = complete_mixing(config["n_nodes"])
    for n_byzantine in config["byzantine_values"]:
        for seed in config["ablation_seeds"]:
            dataset = make_federated_binary_data(
                seed=seed,
                n_nodes=config["n_nodes"],
                samples_per_node=config["samples_per_node"],
                test_samples_per_node=config["test_samples_per_node"],
                n_features=config["n_features"],
                heterogeneity=config["heterogeneity"],
                label_noise=config["label_noise"],
            )
            common = _common(config, seed)
            for robust, name in [
                (False, "Mean aggregation"),
                (True, "Coordinate median"),
            ]:
                history = run_dpsgd(
                    dataset,
                    matrix,
                    algorithm_name=name,
                    n_byzantine=n_byzantine,
                    attack_scale=config["attack_scale"] if n_byzantine else 0.0,
                    robust=robust,
                    **common,
                )
                final = history[-1] | {
                    "seed": seed,
                    "n_byzantine": n_byzantine,
                    "byzantine_fraction": n_byzantine / config["n_nodes"],
                }
                rows.append(final)
    return pd.DataFrame(rows)


def run_real_data_benchmark(config: dict) -> pd.DataFrame:
    """Run the two reproduced algorithms on the offline sklearn dataset."""
    rows: list[dict] = []
    for seed in config["real_data_seeds"]:
        dataset = make_breast_cancer_federated(seed=seed, n_nodes=config["n_nodes"])
        common = _common(config, seed)
        histories = [run_centralized_sgd(dataset, **common)]
        histories.append(
            run_dpsgd(
                dataset,
                ring_mixing(config["n_nodes"]),
                algorithm_name="D-PSGD (ring)",
                **common,
            )
        )
        histories.append(
            run_dpsgd(
                dataset,
                exponential_mixing(config["n_nodes"]),
                algorithm_name="D-PSGD (exponential)",
                **common,
            )
        )
        histories.append(
            run_sgp(dataset, directed_push_matrix(config["n_nodes"]), **common)
        )
        for history in histories:
            for row in history:
                rows.append(row | {"seed": seed, "dataset": "Breast Cancer Wisconsin"})
    return pd.DataFrame(rows)
