"""Benchmark routines and quantitative metrics for the GKP baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from . import channels, states
from .channels import NoiseConfig
from .states import GKPStateSpec
from .utils import numpy_seed, require_qutip
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


@dataclass
class SweepResult:
    noise: float
    fidelity: float


def fidelity_vs_displacement_noise(
    spec: GKPStateSpec,
    noise_levels: Iterable[float],
    sample_size: int = 64,
    seed: int | None = None,
) -> List[SweepResult]:
    """Sweep displacement noise levels and report fidelity to |0_L>."""
    ref_state = states.approximate_square_gkp(spec)
    ref_dm = ref_state * ref_state.dag()
    qt = require_qutip()

    results: List[SweepResult] = []
    with numpy_seed(seed):
        for sigma in noise_levels:
            rho = channels.apply_displacement_noise(
                ref_state,
                std=sigma,
                n_samples=sample_size,
                seed=None if seed is None else seed + 7,
            )
            fidelity = qt.metrics.fidelity(rho, ref_dm)
            results.append(SweepResult(noise=sigma, fidelity=float(fidelity)))
    return results


def fit_exponential_decay(sequence_lengths: Sequence[int], fidelities: Sequence[float]):
    """Fit B + A * exp(-gamma * m) and return model parameters plus AIC/BIC."""
    lengths = np.asarray(sequence_lengths, dtype=float)
    y = np.asarray(fidelities, dtype=float)
    if len(lengths) != len(y):
        raise ValueError("Sequence lengths and fidelities must have the same size.")
    if len(lengths) < 3:
        raise ValueError("At least three samples are required for the exponential fit.")

    B = y[-1]
    adjusted = np.clip(y - B, 1e-9, None)
    log_term = np.log(adjusted)
    slope, intercept = np.polyfit(lengths, log_term, 1)
    gamma = -slope
    A = np.exp(intercept)
    model = A * np.exp(-gamma * lengths) + B
    residuals = y - model
    rss = float(np.sum(residuals**2))
    k = 3  # A, gamma, B
    n = len(lengths)
    if rss <= 0:
        rss = 1e-12
    aic = n * np.log(rss / n) + 2 * k
    bic = n * np.log(rss / n) + k * np.log(n)
    return {
        "A": float(A),
        "gamma": float(gamma),
        "B": float(B),
        "rss": rss,
        "aic": float(aic),
        "bic": float(bic),
    }


def displacement_rb_decay(
    spec: GKPStateSpec,
    noise: NoiseConfig,
    sequence_lengths: Sequence[int],
    seed: int | None = None,
):
    """Approximate displacement RB decay with an exponential model."""
    ref_state = states.approximate_square_gkp(spec)
    ref_dm = ref_state * ref_state.dag()
    qt = require_qutip()
    fidelities: List[float] = []
    with numpy_seed(seed):
        for m in sequence_lengths:
            effective_std = noise.displacement_std * np.sqrt(max(m, 1))
            rho = channels.apply_displacement_noise(
                ref_state,
                std=effective_std,
                n_samples=noise.sample_size,
                seed=None if seed is None else seed + m,
            )
            rho = channels.apply_rotation_noise(
                rho,  # type: ignore[arg-type]
                std=noise.rotation_std * np.sqrt(max(m, 1)),
                n_samples=noise.sample_size,
                seed=None if seed is None else seed + m + 37,
            )
            fidelity = qt.metrics.fidelity(rho, ref_dm)
            fidelities.append(float(fidelity))
    fit = fit_exponential_decay(sequence_lengths, fidelities)
    return {
        "sequence_lengths": list(sequence_lengths),
        "fidelities": fidelities,
        "fit": fit,
    }


def compare_bo_vs_grid_random(
    spec: GKPStateSpec,
    base_noise: NoiseConfig,
    search_range: Tuple[float, float],
    target_fidelity: float,
    max_evals: int = 15,
    seed: int | None = None,
    ucb_beta: float = 2.0,
):
    """Benchmark BO vs grid/random search for the fidelity threshold task.

    Returns a dictionary describing each strategy:
    - history of evaluations (sigma, fidelity)
    - number of evaluations used
    - best sigma achieving fidelity >= target
    """
    qt = require_qutip()
    low, high = search_range
    if low <= 0 or high <= 0 or high <= low:
        raise ValueError("search_range must be positive and strictly increasing.")
    if not (0 < target_fidelity <= 1):
        raise ValueError("target_fidelity must be in (0, 1].")

    ref_state = states.approximate_square_gkp(spec)
    ref_dm = ref_state * ref_state.dag()

    def evaluate_sigma(sigma: float, idx: int) -> float:
        local_noise = NoiseConfig(
            displacement_std=float(sigma),
            rotation_std=base_noise.rotation_std,
            sample_size=base_noise.sample_size,
        )
        rho = channels.composite_noise(
            ref_state,
            local_noise,
            seed=None if seed is None else seed + idx,
        )
        fid = qt.metrics.fidelity(rho, ref_dm)
        return float(fid)

    def summarize(history: List[Dict[str, float]]):
        feasible = [h for h in history if h["fidelity"] >= target_fidelity]
        if feasible:
            best = max(feasible, key=lambda h: h["sigma"])
            return best["sigma"], best["fidelity"]
        return None, None

    def stop_condition(history: List[Dict[str, float]]) -> bool:
        feasible = any(h["fidelity"] >= target_fidelity for h in history)
        infeasible = any(h["fidelity"] < target_fidelity for h in history)
        return feasible and infeasible

    # Grid search
    grid_history: List[Dict[str, float]] = []
    for idx, sigma in enumerate(np.linspace(low, high, max_evals)):
        fid = evaluate_sigma(float(sigma), idx)
        grid_history.append({"sigma": float(sigma), "fidelity": fid})
        if stop_condition(grid_history):
            break
    grid_best_sigma, grid_best_fid = summarize(grid_history)

    # Random search
    rng = np.random.default_rng(seed)
    random_history: List[Dict[str, float]] = []
    for idx in range(max_evals):
        sigma = rng.uniform(low, high)
        fid = evaluate_sigma(float(sigma), idx + 1000)
        random_history.append({"sigma": float(sigma), "fidelity": fid})
        if stop_condition(random_history):
            break
    random_best_sigma, random_best_fid = summarize(random_history)

    # Bayesian optimization (Gaussian process UCB)
    gp_history: List[Dict[str, float]] = []
    initial_points = [low, high]
    for idx, sigma in enumerate(initial_points):
        fid = evaluate_sigma(float(sigma), idx + 2000)
        gp_history.append({"sigma": float(sigma), "fidelity": fid})
    evaluations = len(gp_history)
    while evaluations < max_evals and not stop_condition(gp_history):
        X = np.array([[h["sigma"]] for h in gp_history])
        y = np.array([h["fidelity"] for h in gp_history])
        kernel = ConstantKernel(1.0, (1e-2, 10.0)) * Matern(length_scale=0.1, nu=2.5) + WhiteKernel(
            noise_level=1e-6, noise_level_bounds=(1e-8, 1e-2)
        )
        gp = GaussianProcessRegressor(kernel=kernel, alpha=0.0, normalize_y=True, n_restarts_optimizer=2)
        gp.fit(X, y)
        candidate_grid = np.linspace(low, high, 200).reshape(-1, 1)
        mean, std = gp.predict(candidate_grid, return_std=True)
        acquisition = mean + np.sqrt(ucb_beta) * std
        ordered = np.argsort(-acquisition)
        chosen_sigma = None
        for idx_candidate in ordered:
            sigma = float(candidate_grid[idx_candidate, 0])
            if all(abs(sigma - h["sigma"]) > 1e-4 for h in gp_history):
                chosen_sigma = sigma
                break
        if chosen_sigma is None:
            chosen_sigma = float(candidate_grid[ordered[0], 0])
        fid = evaluate_sigma(float(chosen_sigma), evaluations + 3000)
        gp_history.append({"sigma": float(chosen_sigma), "fidelity": fid})
        evaluations += 1

    gp_best_sigma, gp_best_fid = summarize(gp_history)

    return {
        "target_fidelity": target_fidelity,
        "search_range": [low, high],
        "strategies": {
            "grid": {
                "evaluations": len(grid_history),
                "best_sigma": grid_best_sigma,
                "best_fidelity": grid_best_fid,
                "history": grid_history,
            },
            "random": {
                "evaluations": len(random_history),
                "best_sigma": random_best_sigma,
                "best_fidelity": random_best_fid,
                "history": random_history,
            },
            "bo_ucb": {
                "evaluations": len(gp_history),
                "best_sigma": gp_best_sigma,
                "best_fidelity": gp_best_fid,
                "history": gp_history,
            },
        },
    }
