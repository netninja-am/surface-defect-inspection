"""
Configuration loading utilities for surface defect experiments.
"""

from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    """Loads a YAML configuration file into a dictionary."""
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


__all__ = ["load_config"]

