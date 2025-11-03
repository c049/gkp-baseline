# gkp-baseline - Trapped-Ion GKP Baseline

This repository codifies a reproducible trapped-ion GKP (Gottesman-Kitaev-Preskill) baseline. It simulates approximate lattice GKP code states with QuTiP, sweeps displacement and rotation noise resources, and delivers automated displacement randomized benchmarking (RB) fits together with publication-ready figures and a PDF snapshot.

## How it supports trapped-ion GKP research
- **Fidelity vs resources/noise:** `analysis.export_figures` plots `fidelity_vs_noise.png`, showing how logical fidelity degrades with displacement noise variance, directly supporting the "fidelity vs resources" metric.
- **Automated RB/displacement RB:** `benchmarks.displacement_rb_decay` returns exponential decay fits with AIC/BIC and residuals, and `analysis.export_report_pdf` exports the figure set for rapid review.
- **Reproducibility and robustness:** `params/gkp.yaml` locks seeds and physical parameters, `tests/` covers I/O, RB fitting, logical measurements, and artifact regression, and `data/sample/` provides sanitized noise scans and spectra for quick demos.
- **Ready-to-run evidence:** `out/figures/*.png` contains example outputs so stakeholders grasp the value in seconds; `notebooks/gkp_baselines.ipynb` now wires in `data/sample/noise_spectrum.csv` and the BO vs grid/random efficiency comparison to document sample-efficiency gains.

## Repository layout
```
params/gkp.yaml            # Main configuration entry point
scripts/run.py             # One-click simulation/analysis driver
src/gkp/                   # States, noise channels, benchmarks, analytics
notebooks/gkp_baselines.ipynb
out/figures/*.png          # Example figures (fidelity curve, RB decay)
tests/                     # Pytest suites for core components
data/sample/               # Example displacement-noise CSV
```

## How to run
1. Install dependencies (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
2. Execute the baseline:
   ```bash
   python scripts/run.py --config params/gkp.yaml
   ```
   Use `--output` to override the directory defined in the YAML (`experiment.output_dir`).
3. Inspect the generated assets:
   - Figures: `out/figures/fidelity_vs_noise.png`, `out/figures/displacement_rb_decay.png`
   - PDF snapshot: `out/report.pdf`
   - Data: `out/fidelity_vs_noise.csv`, `out/results.json`

## Extension ideas
1. Extend the BO module to support alternative acquisition functions (EI/PI) and constrained objectives.
2. Replace the sample noise spectrum with measured trapped-ion calibration data to drive scenario-specific studies.
3. Integrate automated CI runs that regenerate `out/` assets and update the regression hashes when figures legitimately change.
