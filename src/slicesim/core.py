from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable

import simpy

from .utils import distance


@dataclass
class Distributor:
    name: str
    distribution: Callable
    params: list[float]
    divide_scale: float = 1.0

    def generate(self) -> float:
        return self.distribution(*self.params)

    def generate_scaled(self) -> float:
        return self.generate() / self.divide_scale

    def movement(self) -> tuple[float, float]:
        return self.generate_scaled(), self.generate_scaled()


@dataclass
class Coverage:
    center: tuple[float, float]
    radius: float

    def contains(self, x: float, y: float) -> bool:
        return distance((x, y), self.center) <= self.radius


@dataclass
class NetworkSlice:
    env: simpy.Environment
    name: str
    ratio: float
    connected_users: int
    user_share: float
    delay_tolerance: float
    qos_class: int
    bandwidth_guaranteed: float
    bandwidth_max: float
    allocated_capacity: float
    usage_pattern: Distributor
    capacity: simpy.Container = field(init=False)
    blocked_requests: int = 0
    handovers: int = 0
    connection_attempts: int = 0
    served_bandwidth: float = 0.0

    def __post_init__(self) -> None:
        self.capacity = simpy.Container(self.env, capacity=self.allocated_capacity, init=self.allocated_capacity)

    def get_consumable_share(self) -> float:
        users = max(self.connected_users, 1)
        fair_share = self.allocated_capacity / users
        remaining_capacity = max(0.0, self.allocated_capacity - self.served_bandwidth)
        return max(0.0, min(fair_share, self.bandwidth_max, remaining_capacity))

    def is_available(self) -> bool:
        next_share = self.allocated_capacity / max(self.connected_users + 1, 1)
        return next_share >= self.bandwidth_guaranteed

    def estimated_delay(self) -> float:
        load = self.load_ratio
        priority_penalty = max(self.qos_class, 1) * 0.15
        return 0.5 + priority_penalty + 10.0 * load * load

    @property
    def used_bandwidth(self) -> float:
        return self.served_bandwidth

    @property
    def load_ratio(self) -> float:
        return self.used_bandwidth / self.capacity.capacity if self.capacity.capacity else 0.0

    @property
    def sla_violated(self) -> bool:
        return self.estimated_delay() > self.delay_tolerance


@dataclass
class BaseStation:
    pk: int
    coverage: Coverage
    capacity_bandwidth: float
    slices: list[NetworkSlice]
    station_type: str = "micro"

    def get_slice(self, index: int) -> NetworkSlice:
        return self.slices[index]


@dataclass
class Client:
    pk: int
    x: float
    y: float
    mobility_pattern: Distributor
    usage_freq: float
    subscribed_slice_index: int
    base_station: BaseStation | None = None
    connected: bool = False
    usage_remaining: float = 0.0
    last_usage: float = 0.0
    closest_base_stations: list[tuple[float, BaseStation]] = field(default_factory=list)

    def get_slice(self) -> NetworkSlice | None:
        if self.base_station is None:
            return None
        return self.base_station.get_slice(self.subscribed_slice_index)

    def maybe_request(self) -> bool:
        network_slice = self.get_slice()
        if self.usage_remaining > 0 or network_slice is None:
            return False
        if random_value() < self.usage_freq:
            self.usage_remaining = float(network_slice.usage_pattern.generate())
            return True
        return False

    def connect(self) -> bool:
        network_slice = self.get_slice()
        if network_slice is None or self.connected:
            return False
        network_slice.connection_attempts += 1
        if network_slice.is_available():
            network_slice.connected_users += 1
            self.connected = True
            return True
        network_slice.blocked_requests += 1
        return False

    def disconnect(self) -> None:
        network_slice = self.get_slice()
        if self.connected and network_slice is not None:
            network_slice.connected_users = max(0, network_slice.connected_users - 1)
        self.connected = False
        self.last_usage = 0.0

    def consume(self) -> None:
        network_slice = self.get_slice()
        if not self.connected or network_slice is None or self.usage_remaining <= 0:
            return
        amount = min(network_slice.get_consumable_share(), self.usage_remaining)
        if amount <= 0:
            return
        self.last_usage = amount
        self.usage_remaining -= amount
        network_slice.served_bandwidth += amount
        if self.usage_remaining <= 0:
            self.disconnect()

    def move(self, area: tuple[tuple[float, float], tuple[float, float]]) -> None:
        dx, dy = self.mobility_pattern.movement()
        (xmin, xmax), (ymin, ymax) = area
        self.x = min(max(self.x + dx, xmin), xmax)
        self.y = min(max(self.y + dy, ymin), ymax)


def random_value() -> float:
    import random
    return random.random()
