from __future__ import annotations

import math
import random
from collections.abc import Callable


def get_distribution(name: str) -> Callable:
    distributions = {
        "randrange": random.randrange,
        "randint": random.randint,
        "random": random.random,
        "uniform": random.uniform,
        "triangular": random.triangular,
        "beta": random.betavariate,
        "expo": random.expovariate,
        "gamma": random.gammavariate,
        "gauss": random.gauss,
        "lognorm": random.lognormvariate,
        "normal": random.normalvariate,
        "vonmises": random.vonmisesvariate,
        "pareto": random.paretovariate,
        "weibull": random.weibullvariate,
    }
    if name not in distributions:
        raise ValueError(f"Unknown distribution: {name}")
    return distributions[name]


def weighted_index(weights: list[float]) -> int:
    return random.choices(range(len(weights)), weights=weights, k=1)[0]


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def format_bps(size: float) -> str:
    labels = ["", "K", "M", "G", "T", "P"]
    idx = 0
    while abs(size) >= 1000 and idx < len(labels) - 1:
        size /= 1000
        idx += 1
    return f"{size:.2f} {labels[idx]}bps"
