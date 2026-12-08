"""Safety filters for risky actions before execution."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _relative_distances(observation) -> Tuple[float, float]:
    ego = observation[0]
    ego_x, ego_y = ego[1], ego[2]
    forward = []
    lateral = []
    for idx, veh in enumerate(observation[1:], start=1):
        presence, x, y, vx, vy = veh
        if not presence:
            continue
        dx = x - ego_x
        dy = y - ego_y
        if dx >= 0:
            forward.append(dx)
        if abs(dy) < 4.0:
            lateral.append((dx, dy))
    min_forward = min(forward) if forward else float("inf")
    min_lateral = min(lateral)[0] if lateral else float("inf")
    return min_forward, min_lateral


def safe_filter(observation, action: Dict[str, int], speed_threshold: float = 8.0) -> Tuple[Dict[str, int], bool]:
    """Override dangerous acceleration or lane changes with safer actions."""
    action_id = action.get("action_id")
    min_forward, min_lateral = _relative_distances(observation)
    safety_applied = False

    # Mapping from OutputParser: 0: left, 1: keep/idle, 2: right, 3: accelerate, 4: decelerate
    if action_id == 3 and min_forward < speed_threshold:
        action_id = 4
        safety_applied = True
    if action_id in (0, 2) and min_lateral < 5.0:
        action_id = 1
        safety_applied = True

    action["action_id"] = action_id
    return action, safety_applied
