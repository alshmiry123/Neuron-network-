from pathlib import Path

import numpy as np

from slicesim.config import load_config
from slicesim.rl_env import SliceEnv
from slicesim.simulation import run_simulation

CONFIG = Path("configs/ex_input.yml")


def test_config_validates():
    data = load_config(CONFIG)
    assert len(data["slices"]) == 7
    assert len(data["base_stations"]) == 22


def test_short_simulation_runs(tmp_path):
    data = load_config(CONFIG)
    data["settings"]["num_clients"] = 20
    data["settings"]["simulation_time"] = 3
    data["settings"]["metrics_file"] = str(tmp_path / "metrics.csv")
    df = run_simulation(data)
    assert len(df) == 3
    assert {"connected_ratio", "usage_ratio", "block_ratio", "handover_ratio", "sla_violation_ratio"}.issubset(df.columns)


def test_rl_env_step(tmp_path):
    env = SliceEnv(CONFIG, output_dir=tmp_path, lightweight=True, train_clients=20, train_simulation_time=2, max_steps=2)
    obs, _ = env.reset(seed=123)
    assert obs.shape == (10,)
    obs, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert obs.shape == (10,)
    assert np.isfinite(reward)
    assert not truncated
    assert "connected_ratio" in info
    env.close()
