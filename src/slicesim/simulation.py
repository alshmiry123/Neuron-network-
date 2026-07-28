from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import simpy
from sklearn.neighbors import KDTree

from .config import load_config
from .core import BaseStation, Client, Coverage, Distributor, NetworkSlice
from .utils import get_distribution, weighted_index


def build_simulation(data: dict[str, Any]) -> tuple[simpy.Environment, list[BaseStation], list[Client], tuple[tuple[float, float], tuple[float, float]]]:
    env = simpy.Environment()
    settings = data["settings"]
    x_cfg = settings["statistics_params"]["x"]
    y_cfg = settings["statistics_params"]["y"]
    area = ((float(x_cfg["min"]), float(x_cfg["max"])), (float(y_cfg["min"]), float(y_cfg["max"])))

    usage_patterns = {
        name: Distributor(
            name=name,
            distribution=get_distribution(info["usage_pattern"]["distribution"]),
            params=list(info["usage_pattern"]["params"]),
        )
        for name, info in data["slices"].items()
    }

    base_stations: list[BaseStation] = []
    for idx, bs_cfg in enumerate(data["base_stations"]):
        slices: list[NetworkSlice] = []
        for name, sl_cfg in data["slices"].items():
            ratio = float(bs_cfg["ratios"][name])
            allocated = float(bs_cfg["capacity_bandwidth"]) * ratio
            slices.append(NetworkSlice(
                env=env,
                name=name,
                ratio=ratio,
                connected_users=0,
                user_share=float(sl_cfg["client_weight"]),
                delay_tolerance=float(sl_cfg["delay_tolerance"]),
                qos_class=int(sl_cfg["qos_class"]),
                bandwidth_guaranteed=float(sl_cfg["bandwidth_guaranteed"]),
                bandwidth_max=float(sl_cfg["bandwidth_max"]),
                allocated_capacity=allocated,
                usage_pattern=usage_patterns[name],
            ))
        base_stations.append(BaseStation(
            pk=idx,
            coverage=Coverage((float(bs_cfg["x"]), float(bs_cfg["y"])), float(bs_cfg["coverage"])),
            capacity_bandwidth=float(bs_cfg["capacity_bandwidth"]),
            slices=slices,
            station_type=bs_cfg.get("type", "micro"),
        ))

    mobility_patterns = []
    mobility_weights = []
    for name, mb_cfg in data["mobility_patterns"].items():
        mobility_patterns.append(Distributor(
            name=name,
            distribution=get_distribution(mb_cfg["distribution"]),
            params=list(mb_cfg["params"]),
        ))
        mobility_weights.append(float(mb_cfg["client_weight"]))

    slice_weights = [float(info["client_weight"]) for info in data["slices"].values()]
    usage_cfg = data["clients"]["usage_frequency"]
    usage_dist = Distributor(
        name="usage_frequency",
        distribution=get_distribution(usage_cfg["distribution"]),
        params=list(usage_cfg["params"]),
        divide_scale=float(usage_cfg.get("divide_scale", 1)),
    )
    loc_x = data["clients"]["location"]["x"]
    loc_y = data["clients"]["location"]["y"]
    x_dist = get_distribution(loc_x["distribution"])
    y_dist = get_distribution(loc_y["distribution"])

    clients: list[Client] = []
    for idx in range(int(settings["num_clients"])):
        clients.append(Client(
            pk=idx,
            x=float(x_dist(*loc_x["params"])),
            y=float(y_dist(*loc_y["params"])),
            mobility_pattern=mobility_patterns[weighted_index(mobility_weights)],
            usage_freq=float(np.clip(usage_dist.generate_scaled(), 0.0, 1.0)),
            subscribed_slice_index=weighted_index(slice_weights),
        ))
    assign_nearest_base_stations(clients, base_stations, int(settings.get("limit_closest_base_stations", 8)))
    return env, base_stations, clients, area


def assign_nearest_base_stations(clients: list[Client], base_stations: list[BaseStation], limit: int) -> None:
    if not clients or not base_stations:
        return
    limit = max(1, min(limit, len(base_stations)))
    tree = KDTree([bs.coverage.center for bs in base_stations], leaf_size=2)
    distances, indices = tree.query([(c.x, c.y) for c in clients], k=limit)
    for client, ds, idxs in zip(clients, distances, indices):
        client.closest_base_stations = [(float(d), base_stations[int(i)]) for d, i in zip(ds, idxs)]
        client.base_station = None
        for d, bs in client.closest_base_stations:
            if d <= bs.coverage.radius:
                client.base_station = bs
                break


def collect_metrics(time_step: int, base_stations: list[BaseStation], clients: list[Client], area: tuple[tuple[float, float], tuple[float, float]]) -> dict[str, float]:
    total_clients = len(clients)
    connected_clients = sum(1 for c in clients if c.connected)
    total_capacity = sum(sl.allocated_capacity for bs in base_stations for sl in bs.slices)
    used_bw = sum(sl.used_bandwidth for bs in base_stations for sl in bs.slices)
    attempts = sum(sl.connection_attempts for bs in base_stations for sl in bs.slices)
    blocked = sum(sl.blocked_requests for bs in base_stations for sl in bs.slices)
    handovers = sum(sl.handovers for bs in base_stations for sl in bs.slices)
    sla = np.mean([float(sl.sla_violated) for bs in base_stations for sl in bs.slices]) if base_stations else 0.0
    covered = 0
    for c in clients:
        if any(bs.coverage.contains(c.x, c.y) for bs in base_stations):
            covered += 1
    return {
        "time": time_step,
        "connected_clients": connected_clients,
        "connected_ratio": connected_clients / total_clients if total_clients else 0.0,
        "bandwidth_usage": used_bw,
        "total_clients": total_clients,
        "total_capacity": total_capacity,
        "usage_ratio": used_bw / total_capacity if total_capacity else 0.0,
        "coverage_ratio": covered / total_clients if total_clients else 0.0,
        "block_ratio": blocked / attempts if attempts else 0.0,
        "handover_ratio": handovers / attempts if attempts else 0.0,
        "sla_violation_ratio": float(sla),
    }


def run_simulation(config: str | Path | dict[str, Any]) -> pd.DataFrame:
    data = load_config(config) if not isinstance(config, dict) else copy.deepcopy(config)
    seed = data.get("settings", {}).get("random_seed")
    if seed is not None:
        random.seed(int(seed)); np.random.seed(int(seed))
    _, base_stations, clients, area = build_simulation(data)
    rows = []
    steps = int(data["settings"]["simulation_time"])
    limit = int(data["settings"].get("limit_closest_base_stations", 8))
    for step in range(steps):
        for bs in base_stations:
            for sl in bs.slices:
                sl.served_bandwidth = 0.0
                sl.connection_attempts = 0
                sl.blocked_requests = 0
                sl.handovers = 0
        assign_nearest_base_stations(clients, base_stations, limit)
        for client in clients:
            client.move(area)
            if client.base_station is None:
                client.disconnect(); continue
            if not client.base_station.coverage.contains(client.x, client.y):
                client.disconnect(); client.base_station = None; continue
            if client.maybe_request() and not client.connected:
                client.connect()
            client.consume()
        rows.append(collect_metrics(step, base_stations, clients, area))
    df = pd.DataFrame(rows)
    metrics_file = data["settings"].get("metrics_file")
    if metrics_file:
        Path(metrics_file).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(metrics_file, index=False)
    return df
