from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dml_security.experiment import (
    run_attack_ablation,
    run_heterogeneity_ablation,
    run_real_data_benchmark,
    summarize,
)
from dml_security.plots import create_ablation_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Run robustness and real-data ablations")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "ablations.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))

    results = ROOT / "artifacts" / "results"
    results.mkdir(parents=True, exist_ok=True)
    heterogeneity = run_heterogeneity_ablation(config)
    attacks = run_attack_ablation(config)
    real_curves = run_real_data_benchmark(config)
    heterogeneity.to_csv(results / "heterogeneity_ablation.csv", index=False)
    attacks.to_csv(results / "byzantine_ablation.csv", index=False)
    real_curves.to_csv(results / "real_data_curves.csv", index=False)
    summarize(real_curves).to_csv(results / "real_data_summary.csv", index=False)
    create_ablation_plots(
        heterogeneity, attacks, real_curves, ROOT / "artifacts" / "figures"
    )
    print(
        f"Saved {len(heterogeneity)} heterogeneity rows, {len(attacks)} attack rows, "
        f"and {len(real_curves)} real-data curve rows."
    )


if __name__ == "__main__":
    main()
