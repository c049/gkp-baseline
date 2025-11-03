#!/usr/bin/env python3
"""Entry point for running the GKP baseline simulation and analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.gkp import analysis, benchmarks, io
from src.gkp.channels import NoiseConfig
from src.gkp.io import dump_results_json, load_config
from src.gkp.states import GKPStateSpec


def parse_args():
    parser = argparse.ArgumentParser(description="Run the trapped-ion GKP baseline study")
    parser.add_argument(
        "--config",
        type=str,
        default="params/gkp.yaml",
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory (overrides experiment.output_dir in the config)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = Path(
        args.output or cfg.experiment.get("output_dir") or "out"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    gkp_spec = GKPStateSpec(**cfg.gkp)
    sweep = benchmarks.fidelity_vs_displacement_noise(
        gkp_spec,
        cfg.analysis.get("displacement_sigma", [0.0, 0.05, 0.1, 0.2]),
        sample_size=cfg.analysis.get("monte_carlo", 64),
        seed=cfg.experiment.get("seed"),
    )

    noise_cfg = NoiseConfig(
        displacement_std=cfg.rb.get("displacement_std", 0.1),
        rotation_std=cfg.rb.get("rotation_std", 0.05),
        sample_size=cfg.rb.get("sample_size", 64),
    )
    rb_lengths: List[int] = cfg.rb.get("sequence_lengths", [1, 2, 4, 8, 12])
    rb_payload = benchmarks.displacement_rb_decay(
        gkp_spec,
        noise_cfg,
        sequence_lengths=rb_lengths,
        seed=cfg.experiment.get("seed"),
    )

    figs = analysis.export_figures(out_dir / "figures", sweep, rb_payload)
    analysis.export_report_pdf(out_dir / "report.pdf", sweep, rb_payload)
    analysis.export_csv(out_dir / "fidelity_vs_noise.csv", sweep)

    dump_results_json(
        out_dir / "results.json",
        {
            "config": cfg.raw,
            "fidelity_vs_noise": [r.__dict__ for r in sweep],
            "rb_decay": rb_payload,
            "figures": {k: str(v) for k, v in figs.items()},
        },
    )
    print(f"Experiment finished. Results written to {out_dir}")


if __name__ == "__main__":
    main()
