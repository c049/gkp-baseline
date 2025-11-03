"""Noise channel models for the trapped-ion GKP baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import numpy_seed, require_qutip


@dataclass
class NoiseConfig:
    displacement_std: float = 0.1
    rotation_std: float = 0.05
    sample_size: int = 64


def _rotation_operator(cutoff: int, theta: float):
    qt = require_qutip()
    number = qt.num(cutoff)
    return (+1j * theta * number).expm()


def apply_displacement_noise(state, std: float, n_samples: int = 32, seed: int | None = None):
    """Apply random displacement noise and return a mixed state density matrix."""
    qt = require_qutip()
    cutoff = state.shape[0]
    rho = 0
    with numpy_seed(seed):
        for _ in range(n_samples):
            dx, dp = np.random.normal(scale=std, size=2)
            alpha = (dx + 1j * dp) / np.sqrt(2)
            D = qt.displace(cutoff, alpha)
            if state.isket:
                noisy_state = D * state
                rho += noisy_state * noisy_state.dag()
            else:
                rho += D * state * D.dag()
    rho /= n_samples
    return rho


def apply_rotation_noise(state, std: float, n_samples: int = 32, seed: int | None = None):
    """Apply phase-rotation noise, modeling motional frequency drift."""
    cutoff = state.shape[0]
    rho = 0
    with numpy_seed(seed):
        for _ in range(n_samples):
            theta = np.random.normal(scale=std)
            R = _rotation_operator(cutoff, theta)
            if state.isket:
                noisy_state = R * state
                rho += noisy_state * noisy_state.dag()
            else:
                rho += R * state * R.dag()
    rho /= n_samples
    return rho


def composite_noise(state, config: NoiseConfig, seed: int | None = None):
    """Combine displacement and rotation noise according to the configuration."""
    rho = apply_displacement_noise(
        state,
        std=config.displacement_std,
        n_samples=config.sample_size,
        seed=None if seed is None else seed + 1,
    )
    mixed_state = 0
    with numpy_seed(seed):
        # Monte Carlo average over rotation noise on the density matrix
        for _ in range(config.sample_size):
            theta = np.random.normal(scale=config.rotation_std)
            R = _rotation_operator(state.shape[0], theta)
            noisy = R * rho * R.dag()
            mixed_state += noisy
    mixed_state /= config.sample_size
    return mixed_state
