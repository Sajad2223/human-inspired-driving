"""Long-tail scenario generator for challenging highway-env configurations."""
from __future__ import annotations

import random
from typing import Dict, Optional

import numpy as np

BASE_CONFIG = {
    "observation": {
        "type": "Kinematics",
        "features": ["presence", "x", "y", "vx", "vy"],
        "absolute": True,
        "normalize": False,
        "vehicles_count": 20,
        "see_behind": True,
    },
    "action": {
        "type": "DiscreteMetaAction",
        "target_speeds": np.linspace(0, 35, 9),
    },
    "duration": 40,
    "vehicles_density": 2.25,
    "show_trajectories": True,
    "render_agent": True,
}


def _with_seed(seed: Optional[int]) -> random.Random:
    rng = random.Random()
    if seed is not None:
        rng.seed(seed)
    return rng


def generate_scenario_config(seed: Optional[int], scenario_type: str) -> Dict:
    """
    Build a highway-env configuration for a specific long-tail scenario.

    Parameters
    ----------
    seed: Optional[int]
        Deterministic seed for reproducibility.
    scenario_type: str
        Name of the scenario template.
    """
    rng = _with_seed(seed)
    config = BASE_CONFIG.copy()

    # Shared knobs
    config["duration"] = rng.randint(30, 60)
    config["vehicles_density"] = rng.uniform(1.5, 3.0)

    scenario_type = scenario_type.lower()
    if scenario_type == "high_speed_cutin":
        config.update(
            {
                "controlled_vehicles": 1,
                "other_vehicles_type": "highway_env.vehicle.behavior.AggressiveVehicle",
                "speed_limit": 38,
            }
        )
    elif scenario_type == "partial_occlusion":
        config.update(
            {
                "observation": {
                    **config["observation"],
                    "see_behind": False,
                    "vehicles_count": 25,
                },
                "simulation_frequency": 15,
            }
        )
    elif scenario_type == "erratic_brake":
        config.update(
            {
                "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle",
                "vehicles_density": 2.8,
                "collision_reward": -5,
            }
        )
    elif scenario_type == "aggressive_merge":
        config.update(
            {
                "lanes_count": 4,
                "vehicles_density": 3.2,
                "other_vehicles_type": "highway_env.vehicle.behavior.AggressiveVehicle",
            }
        )
    elif scenario_type == "stalled_shoulder":
        config.update(
            {
                "observation": {
                    **config["observation"],
                    "vehicles_count": 22,
                },
                "initial_spacing": 2.0,
                "collision_reward": -10,
            }
        )
    elif scenario_type == "construction_zone":
        config.update(
            {
                "lanes_count": 3,
                "vehicles_density": 3.5,
                "observation": {
                    **config["observation"],
                    "features": ["presence", "x", "y", "vx", "vy", "heading"],
                },
            }
        )
    else:
        raise ValueError(f"Unknown scenario_type: {scenario_type}")

    config["scenario_type"] = scenario_type
    config["seed"] = seed
    return config


def sample_random_longtail(seed: Optional[int] = None, curriculum: bool = False) -> Dict:
    """Sample and parameterize a long-tail scenario configuration."""
    rng = _with_seed(seed)
    scenario_pool = [
        "high_speed_cutin",
        "partial_occlusion",
        "erratic_brake",
        "aggressive_merge",
        "stalled_shoulder",
        "construction_zone",
    ]

    if curriculum:
        # Ramp difficulty by seed to make evaluation more repeatable.
        stage = (seed or 0) % len(scenario_pool)
        scenario_type = scenario_pool[stage]
    else:
        scenario_type = rng.choice(scenario_pool)

    return generate_scenario_config(seed, scenario_type)
