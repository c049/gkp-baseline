"""Configuration and data I/O helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class ExperimentConfig:
    """Wrapper around the experiment configuration dictionary."""

    raw: Dict[str, Any]

    @property
    def experiment(self) -> Dict[str, Any]:
        return self.raw.get("experiment", {})

    @property
    def gkp(self) -> Dict[str, Any]:
        return self.raw.get("gkp", {})

    @property
    def rb(self) -> Dict[str, Any]:
        return self.raw.get("rb", {})

    @property
    def analysis(self) -> Dict[str, Any]:
        return self.raw.get("analysis", {})


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML configuration file and return an ExperimentConfig."""
    with open(path, "r", encoding="utf-8") as fp:
        data = yaml.safe_load(fp)
    return ExperimentConfig(raw=data)


def dump_results_json(path: str | Path, payload: Dict[str, Any]) -> None:
    """Serialize experiment results to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
