"""GKP code state construction and basic metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .utils import require_qutip


@dataclass
class GKPStateSpec:
    """Specification for an approximate square-lattice GKP state."""

    logical: str  # "0", "1", "+", or "-"
    cutoff: int = 60
    delta: float = 0.25  # Gaussian envelope width
    grid_range: int = 5  # Number of grid points to keep


def _logical_shift(logical: str) -> float:
    if logical not in {"0", "1", "+", "-"}:
        raise ValueError(f"Unknown GKP logical state: {logical}")
    if logical in {"0", "1"}:
        return 0.0 if logical == "0" else np.sqrt(np.pi)
    return 0.5 * np.sqrt(np.pi) if logical == "+" else -0.5 * np.sqrt(np.pi)


def approximate_square_gkp(spec: GKPStateSpec):
    """Generate a Gaussian approximation to a square-lattice GKP logical state."""
    qt = require_qutip()
    cutoff = spec.cutoff
    # Start from the vacuum, apply squeezing followed by displacements.
    vacuum = qt.basis(cutoff, 0)
    squeeze = qt.squeeze(cutoff, np.log(1 / spec.delta))
    squeezed_vacuum = squeeze * vacuum

    grid_points = np.arange(-spec.grid_range, spec.grid_range + 1)
    state = 0
    shift = _logical_shift(spec.logical)
    for k in grid_points:
        displacement = np.sqrt(np.pi) * (2 * k) + shift
        D = qt.displace(cutoff, displacement)
        envelope = np.exp(-0.5 * spec.delta**2 * displacement**2)
        state += envelope * (D * squeezed_vacuum)

    state = state.unit()
    return state


def logical_basis(spec: GKPStateSpec) -> Dict[str, "Qobj"]:
    """Return the logical basis states |0_L> and |1_L>."""
    overrides = spec.__dict__.copy()
    overrides.pop("logical", None)
    zero = approximate_square_gkp(GKPStateSpec(logical="0", **overrides))
    one = approximate_square_gkp(GKPStateSpec(logical="1", **overrides))
    return {"0": zero, "1": one}


def fidelity(state_a, state_b) -> float:
    """Compute the fidelity between two pure states."""
    qt = require_qutip()
    if not isinstance(state_a, qt.Qobj) or not isinstance(state_b, qt.Qobj):
        raise TypeError("Both inputs must be qutip.Qobj instances.")
    overlap = (state_a.dag() * state_b)[0, 0]
    return float(np.abs(overlap) ** 2)


def logical_measure_probabilities(state, spec: GKPStateSpec) -> Dict[str, float]:
    """Return the projection probabilities onto the logical basis."""
    basis = logical_basis(spec)
    probs: Dict[str, float] = {}
    for key, ref in basis.items():
        probs[key] = fidelity(state, ref)
    total = sum(probs.values())
    if total > 0:
        probs = {k: v / total for k, v in probs.items()}
    return probs
