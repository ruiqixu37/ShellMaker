"""JSON serialization helpers for building data structures."""

from __future__ import annotations

import numpy as np


def convert_for_json(obj):
    """Recursively convert numpy arrays to plain Python lists for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_for_json(item) for item in obj]
    return obj
