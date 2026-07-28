from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import load_config, save_config
from .simulation import run_simulation


class SliceEnv(gym.Env):
    """PPO environment that learns per-slice bandwidth ratios by BS type.

    The action vector has shape ``number_of_bs_types * number_of_slices``.
    Each group is converted with softmax, so all ratios for one base-station
    type are positive and sum to one.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path: str | Path,
        output_dir: str | Path | None = None,
        lightweight: bool = False,
        max_steps: int = 30,
        train_clients: int = 300,
        train_simulation_time: int = 60,
    ):
        super().__init__()
        self.config_path = Path(config_path)
        self.base_config = load_config(self.config_path)
        self.slice_keys = list(self.base_config["slices"].keys())
        self.bs_types = sorted({bs.get("type", "micro") for bs in self.base_config["base_stations"]})
        self.lightweight = lightweight
        self.max_steps = max_steps
        self.train_clients = train_clients
        self.train_simulation_time = train_simulation_time
        self.current_step = 0
        self.best_config: dict[str, Any] | None = None
        self.best_reward = -np.inf
        self.temp_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="slicesim_rl_"))
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_file = self.temp_dir / "metrics.csv"
        self.current_config = copy.deepcopy(self.base_config)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(len(self.bs_types) * len(self.slice_keys),), dtype=np.float32)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(10,), dtype=np.float32)

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_config = copy.deepcopy(self.base_config)
        self._prepare_config()
        return self._initial_state(), {}

    def step(self, action):
        self.current_step += 1
        action = np.asarray(action, dtype=np.float32)
        self._apply_action(action)
        self._prepare_config()
        df = run_simulation(self.current_config)
        state, reward, info = self._state_reward_from_metrics(df)
        terminated = self.current_step >= self.max_steps
        truncated = False
        if reward > self.best_reward:
            self.best_reward = reward
            self.best_config = copy.deepcopy(self.current_config)
            save_config(self.best_config, self.temp_dir / "best_config.yml")
        return state, reward, terminated, truncated, info

    def _prepare_config(self) -> None:
        self.current_config["settings"]["metrics_file"] = str(self.metrics_file)
        if self.lightweight:
            self.current_config["settings"]["num_clients"] = self.train_clients
            self.current_config["settings"]["simulation_time"] = self.train_simulation_time
            self.current_config["settings"]["logging"] = False
            plotting = self.current_config["settings"].setdefault("plotting_params", {})
            plotting["plotting"] = False
            plotting["save_individual_plots"] = False
            self.current_config["settings"].setdefault("video_recording", {})["enabled"] = False
        self.current_config["settings"]["random_seed"] = int(self.np_random.integers(0, 2**31 - 1))

    def _apply_action(self, action: np.ndarray) -> None:
        raw = np.clip(action, -1, 1).reshape(len(self.bs_types), len(self.slice_keys))
        raw = raw - raw.max(axis=1, keepdims=True)
        exp = np.exp(raw)
        ratios = exp / exp.sum(axis=1, keepdims=True)
        for bs in self.current_config["base_stations"]:
            type_idx = self.bs_types.index(bs.get("type", "micro"))
            for slice_idx, slice_name in enumerate(self.slice_keys):
                bs["ratios"][slice_name] = float(ratios[type_idx, slice_idx])

    def _initial_state(self) -> np.ndarray:
        avg_ratios = np.array([
            np.mean([bs["ratios"][name] for bs in self.current_config["base_stations"]])
            for name in self.slice_keys
        ])
        entropy = -float(np.sum(avg_ratios * np.log(avg_ratios + 1e-9)) / np.log(len(avg_ratios)))
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, entropy, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _state_reward_from_metrics(self, df):
        if df.empty:
            return np.zeros(10, dtype=np.float32), -10.0, {"error": "empty_metrics"}
        connected = float(np.clip(df["connected_ratio"].mean(), 0, 1))
        usage = float(np.clip(df["usage_ratio"].mean(), 0, 1.5))
        usage_norm = min(usage / 1.2, 1.0)
        coverage = float(np.clip(df["coverage_ratio"].mean(), 0, 1))
        block = float(np.clip(df["block_ratio"].mean(), 0, 1))
        handover = float(np.clip(df["handover_ratio"].mean(), 0, 1))
        sla = float(np.clip(df["sla_violation_ratio"].mean(), 0, 1))
        overload = float(np.clip(df["usage_ratio"].gt(1.0).mean(), 0, 1))
        instability = float(np.clip(df["connected_ratio"].std() if len(df) > 1 else 0.0, 0, 1))
        efficiency = usage_norm * (1.0 - overload)
        progress = self.current_step / self.max_steps
        state = np.array([connected, usage_norm, coverage, block, handover, sla, overload, instability, efficiency, progress], dtype=np.float32)
        reward = (
            4.0 * connected
            + 2.0 * coverage
            + 2.0 * efficiency
            - 3.0 * block
            - 1.2 * handover
            - 4.0 * sla
            - 2.0 * overload
            - 0.5 * instability
            - 0.5 * abs(usage_norm - 0.75)
        )
        info = {
            "connected_ratio": connected,
            "usage_ratio": usage,
            "coverage_ratio": coverage,
            "block_ratio": block,
            "handover_ratio": handover,
            "sla_violation_ratio": sla,
            "overload_ratio": overload,
            "efficiency": efficiency,
        }
        return state, float(np.clip(reward, -100, 100)), info

    def close(self) -> None:
        save_config(self.best_config or self.current_config, self.temp_dir / "final_config.yml")
