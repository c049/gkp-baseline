"""Shared utilities for the GKP baseline."""

from __future__ import annotations

import contextlib
import importlib
from typing import Optional


def require_qutip() -> "module":
    """Ensure that QuTiP is available and return the imported module."""
    module = importlib.util.find_spec("qutip")
    if module is None:
        raise ImportError(
            "QuTiP is required for the GKP simulations. "
            "Install it with `pip install qutip==5.*`."
        )
    return importlib.import_module("qutip")


@contextlib.contextmanager
def numpy_seed(seed: Optional[int]):
    """Context manager that temporarily fixes the NumPy random seed."""
    import numpy as np

    if seed is None:
        yield
        return

    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)
