import pytest

from src.gkp import benchmarks, states
from src.gkp.channels import NoiseConfig


def test_fit_exponential_decay_basic():
    lengths = [1, 2, 4, 8]
    fidelities = [0.95, 0.9, 0.82, 0.7]
    fit = benchmarks.fit_exponential_decay(lengths, fidelities)
    assert fit["A"] > 0
    assert fit["gamma"] > 0
    assert fit["B"] < fidelities[0]


def test_displacement_rb_decay_shapes():
    pytest.importorskip("qutip", reason="QuTiP required for this test")
    spec = states.GKPStateSpec(logical="0", cutoff=16, delta=0.35, grid_range=2)
    payload = benchmarks.displacement_rb_decay(
        spec,
        NoiseConfig(displacement_std=0.05, rotation_std=0.02, sample_size=8),
        sequence_lengths=[1, 2, 3],
        seed=42,
    )
    assert payload["fit"]["A"] > 0
    assert len(payload["fidelities"]) == 3


def test_compare_bo_vs_grid_random_structure():
    pytest.importorskip("qutip", reason="QuTiP required for this test")
    spec = states.GKPStateSpec(logical="0", cutoff=12, delta=0.35, grid_range=2)
    base_noise = NoiseConfig(displacement_std=0.04, rotation_std=0.02, sample_size=6)
    report = benchmarks.compare_bo_vs_grid_random(
        spec,
        base_noise,
        search_range=(0.02, 0.1),
        target_fidelity=0.9,
        max_evals=5,
        seed=7,
    )
    assert set(report["strategies"].keys()) == {"grid", "random", "bo_ucb"}
    for info in report["strategies"].values():
        assert "history" in info
        assert info["evaluations"] >= 2
