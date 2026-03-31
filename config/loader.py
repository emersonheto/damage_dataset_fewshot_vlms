import yaml
import argparse
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config file.

    Args:
        config_path: Path to YAML config file

    Returns:
        Dictionary with config parameters
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def merge_configs(args: argparse.Namespace, config: Dict[str, Any]) -> Dict[str, Any]:
    """Merge argparse args with YAML config (args take precedence).

    Args:
        args: Argparse namespace with CLI arguments
        config: Dictionary with YAML config

    Returns:
        Merged dictionary where CLI args override YAML config
    """
    merged = config.copy()
    for key, value in vars(args).items():
        # Only override if arg was explicitly set (not None)
        # and not the special 'config' key
        if value is not None and key != 'config':
            merged[key] = value
    return merged
