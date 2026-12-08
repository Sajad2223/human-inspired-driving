"""Metrics utilities for benchmark analysis."""
from __future__ import annotations

from typing import Dict, List

import numpy as np


def episode_metrics(rewards: List[float], collisions: int, offroad: int) -> Dict[str, float]:
    return {
        "return": float(np.sum(rewards)),
        "mean_reward": float(np.mean(rewards) if rewards else 0.0),
        "collisions": float(collisions),
        "offroad": float(offroad),
    }


def aggregate_metrics(episodes: List[Dict[str, float]]) -> Dict[str, float]:
    if not episodes:
        return {}
    keys = episodes[0].keys()
    return {key: float(np.mean([ep.get(key, 0.0) for ep in episodes])) for key in keys}
