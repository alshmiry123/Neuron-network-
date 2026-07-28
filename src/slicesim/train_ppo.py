from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .rl_env import SliceEnv


class MetricsLogger(BaseCallback):
    def __init__(self, output_dir: Path, save_freq: int = 2000):
        super().__init__()
        self.output_dir = output_dir
        self.save_freq = save_freq
        self.current_reward = 0.0
        self.current_length = 0
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.best_reward = -np.inf

    def _on_step(self) -> bool:
        self.current_reward += float(self.locals["rewards"][0])
        self.current_length += 1
        if bool(self.locals["dones"][0]):
            self.episode_rewards.append(self.current_reward)
            self.episode_lengths.append(self.current_length)
            if self.current_reward > self.best_reward:
                self.best_reward = self.current_reward
            self.current_reward = 0.0
            self.current_length = 0
        return True

    def save(self) -> None:
        np.save(self.output_dir / "rewards.npy", np.asarray(self.episode_rewards, dtype=np.float32))
        np.save(self.output_dir / "episode_lengths.npy", np.asarray(self.episode_lengths, dtype=np.int32))
        with (self.output_dir / "training_summary.json").open("w", encoding="utf-8") as handle:
            json.dump({"best_reward": self.best_reward, "episodes": len(self.episode_rewards)}, handle, indent=2)


def make_env(config: Path, run_dir: Path, lightweight: bool, seed: int):
    def _init():
        env = SliceEnv(config, output_dir=run_dir, lightweight=lightweight)
        env.reset(seed=seed)
        return Monitor(env)
    return _init


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO for dynamic 6G network slicing")
    parser.add_argument("--config", default="configs/ex_input.yml")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lightweight", action="store_true", help="Use smaller training episodes for faster iteration")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    models_dir = output_dir / "models"
    logs_dir = output_dir / "logs"
    checkpoints_dir = output_dir / "checkpoints"
    for path in (models_dir, logs_dir, checkpoints_dir):
        path.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = Path(args.config)
    train_env = DummyVecEnv([make_env(config, output_dir / "train_env", args.lightweight, args.seed)])
    eval_env = DummyVecEnv([make_env(config, output_dir / "eval_env", args.lightweight, args.seed + 1)])
    logger = MetricsLogger(output_dir)
    checkpoint = CheckpointCallback(save_freq=2000, save_path=str(checkpoints_dir), name_prefix="ppo_slicesim")
    evaluator = EvalCallback(eval_env, best_model_save_path=str(models_dir), log_path=str(logs_dir), eval_freq=2000, n_eval_episodes=3)

    hyperparams = {
        "learning_rate": 3e-4,
        "n_steps": 256 if args.lightweight else 1024,
        "batch_size": 64 if args.lightweight else 128,
        "n_epochs": 5 if args.lightweight else 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "seed": args.seed,
    }
    with (output_dir / "hyperparameters.json").open("w", encoding="utf-8") as handle:
        json.dump(hyperparams, handle, indent=2)

    model = PPO("MlpPolicy", train_env, verbose=1, tensorboard_log=str(logs_dir), device="cpu", policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}}, **hyperparams)
    model.learn(total_timesteps=args.timesteps, callback=[logger, checkpoint, evaluator], progress_bar=False)
    model.save(models_dir / "final_model")
    logger.save()
    train_env.close(); eval_env.close()


if __name__ == "__main__":
    main()
