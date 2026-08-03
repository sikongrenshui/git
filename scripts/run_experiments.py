from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dml_security.experiment import run_experiment_suite, save_results
from dml_security.plots import create_all_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Run decentralized-learning experiments")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "main.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    curves = run_experiment_suite(config)
    curves_path, summary_path = save_results(curves, ROOT / "artifacts" / "results")
    create_all_plots(curves, ROOT / "artifacts" / "figures")
    print(f"Saved {len(curves):,} rows to {curves_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()

