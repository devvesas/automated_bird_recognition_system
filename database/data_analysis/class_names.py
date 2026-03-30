"""Shared helper to load class names from classes.yaml."""

import os
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_class_names(yaml_path=None):
    """
    Load class names from classes.yaml.
    Returns a dict {int: str}, e.g. {0: 'Bluethroat', 1: 'Bohemian Waxwing', ...}.
    """
    if yaml_path is None:
        yaml_path = os.path.join(SCRIPT_DIR, "classes.yaml")
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {int(k): v for k, v in data["names"].items()}


def class_label(cls, names=None):
    """Return 'ClassName (N)' if names available, else 'Class N'."""
    if names and cls in names:
        return f"{names[cls]} ({cls})"
    return f"Class {cls}"
