"""Visualization and reporting utilities for the GKP baseline."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .benchmarks import SweepResult


def plot_fidelity_vs_noise(results: Iterable[SweepResult]):
    results = list(results)
    fig, ax = plt.subplots(figsize=(5, 3))
    noises = [r.noise for r in results]
    fidelities = [r.fidelity for r in results]
    ax.plot(noises, fidelities, marker="o", color="#1f77b4", label="Fidelity")
    ax.set_xlabel("Displacement noise sigma")
    ax.set_ylabel("Logical fidelity")
    ax.set_title("GKP fidelity vs displacement noise")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    ax.legend()
    return fig, ax


def plot_rb_decay(sequence_lengths, fidelities, fit):
    fig, ax = plt.subplots(figsize=(5, 3))
    lengths = np.asarray(sequence_lengths, dtype=float)
    ax.plot(lengths, fidelities, "o", label="Simulated")
    model = fit["A"] * np.exp(-fit["gamma"] * lengths) + fit["B"]
    ax.plot(lengths, model, "-", label="Fit")
    ax.set_xlabel("Sequence length (m)")
    ax.set_ylabel("Survival probability")
    ax.set_title("Displacement RB decay")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig, ax


def export_figures(out_dir: str | Path, fidelity_results: List[SweepResult], rb_payload: Dict):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig1, _ = plot_fidelity_vs_noise(fidelity_results)
    path1 = out_dir / "fidelity_vs_noise.png"
    fig1.savefig(path1, dpi=200, bbox_inches="tight")
    plt.close(fig1)

    fig2, _ = plot_rb_decay(
        rb_payload["sequence_lengths"],
        rb_payload["fidelities"],
        rb_payload["fit"],
    )
    path2 = out_dir / "displacement_rb_decay.png"
    fig2.savefig(path2, dpi=200, bbox_inches="tight")
    plt.close(fig2)
    return {"fidelity_vs_noise": path1, "displacement_rb": path2}


def export_report_pdf(path: str | Path, fidelity_results: List[SweepResult], rb_payload: Dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        fig1, _ = plot_fidelity_vs_noise(fidelity_results)
        pdf.savefig(fig1, bbox_inches="tight")
        plt.close(fig1)

        fig2, _ = plot_rb_decay(
            rb_payload["sequence_lengths"],
            rb_payload["fidelities"],
            rb_payload["fit"],
        )
        pdf.savefig(fig2, bbox_inches="tight")
        plt.close(fig2)


def export_csv(path: str | Path, records: Iterable[SweepResult]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["noise", "fidelity"])
        writer.writeheader()
        for item in records:
            writer.writerow(asdict(item))
