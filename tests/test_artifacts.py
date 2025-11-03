import hashlib
from pathlib import Path


EXPECTED_HASHES = {
    "fidelity_vs_noise.png": "d2adfa0477aa6277a50d524afd2e43c1",
    "displacement_rb_decay.png": "4ca2a5d9eb22841993490db32cd98553",
}


def test_sample_figures_regression():
    figures_dir = Path("out/figures")
    for name, expected in EXPECTED_HASHES.items():
        path = figures_dir / name
        assert path.exists(), f"Expected sample figure {path} to exist"
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        assert digest == expected, f"Figure {name} hash changed: {digest}"
