"""Train a simple RL baseline on the long-tail scenarios."""
from __future__ import annotations

import argparse
from typing import Optional

import gymnasium as gym
from stable_baselines3 import DQN

from scenario.longtail_scenarios import sample_random_longtail


def make_env(seed: Optional[int], scenario_type: Optional[str]):
    config = (
        sample_random_longtail(seed=seed)
        if scenario_type is None
        else sample_random_longtail(seed=seed, curriculum=False)
    )
    env = gym.make("highway-v0")
    env.configure(config)
    env.reset(seed=seed)
    return env


def train(args: argparse.Namespace) -> None:
    env = make_env(args.seed, args.scenario)
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=500,
        verbose=1,
    )
    model.learn(total_timesteps=args.timesteps)
    model.save(args.output)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenario", type=str, default=None)
    parser.add_argument("--output", type=str, default="results-db/dqn_baseline")
    args = parser.parse_args()
    train(args)
