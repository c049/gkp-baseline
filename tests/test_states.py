import pytest

from src.gkp import states


def test_logical_measure_normalization():
    pytest.importorskip("qutip", reason="QuTiP required for this test")
    spec = states.GKPStateSpec(logical="0", cutoff=20, delta=0.3, grid_range=3)
    psi = states.approximate_square_gkp(spec)
    probs = states.logical_measure_probabilities(psi, spec)
    assert pytest.approx(sum(probs.values()), rel=1e-6) == 1.0
    assert probs["0"] >= probs["1"]
