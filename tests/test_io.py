from pathlib import Path

from src.gkp import io


def test_load_config_roundtrip(tmp_path: Path):
    cfg = io.load_config("params/gkp.yaml")
    out = tmp_path / "result.json"
    payload = {"hello": "world", "config": cfg.raw}
    io.dump_results_json(out, payload)
    assert out.exists()
    assert out.read_text(encoding="utf-8").startswith("{")
