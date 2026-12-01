"""
metrics.py
----------
Real-time telemetry collector and A/B benchmark tracker for CityFlow AI.

All metrics are computed strictly from observed simulation events (no hardcoded
or synthetic improvements). Supports rolling history for live charts and
apples-to-apples comparison between Traditional Fixed-Time Control (Mode A)
and Multi-Agent Q-Learning Control (Mode B).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional


@dataclass
class ModeSummary:
    """Aggregated performance summary for a single control mode run."""

    mode_name: str
    duration_sim_s: float
    total_vehicles_spawned: int
    total_vehicles_passed: int
    avg_waiting_time_s: float
    avg_queue_length: float
    avg_emergency_response_s: Optional[float]
    emergencies_cleared: int
    avg_congestion_pct: float
    total_congestion_veh_s: float


class MetricsTracker:
    """Tracks live simulation KPIs, time-series history, and emergency response times."""

    def __init__(self, history_maxlen: int = 180) -> None:
        self.history_maxlen = history_maxlen
        self.reset()

    def reset(self) -> None:
        """Clear all recorded metrics and time-series buffers."""
        self.sim_time: float = 0.0
        self.total_spawned: int = 0
        self.total_passed: int = 0
        self.completed_wait_sum: float = 0.0
        self.completed_count: int = 0

        self.sample_count: int = 0
        self.queue_sum: float = 0.0
        self.density_sum: float = 0.0
        self.congestion_veh_seconds: float = 0.0

        self.emergency_response_times: List[float] = []

        # Live rolling chart series
        self.time_series: Deque[float] = deque(maxlen=self.history_maxlen)
        self.wait_series: Deque[float] = deque(maxlen=self.history_maxlen)
        self.density_series: Deque[float] = deque(maxlen=self.history_maxlen)
        self.reward_series: Deque[float] = deque(maxlen=self.history_maxlen)
        self.passed_series: Deque[int] = deque(maxlen=self.history_maxlen)
        self.queue_series: Deque[float] = deque(maxlen=self.history_maxlen)

        self._last_chart_sample_t: float = -1.0

    def record_spawn(self, count: int = 1) -> None:
        self.total_spawned += count

    def record_vehicle_exit(self, total_wait_time: float, is_emergency: bool = False, emergency_elapsed: float | None = None) -> None:
        self.total_passed += 1
        self.completed_count += 1
        self.completed_wait_sum += total_wait_time
        if is_emergency and emergency_elapsed is not None:
            self.emergency_response_times.append(emergency_elapsed)

    def record_emergency_cleared(self, elapsed_seconds: float) -> None:
        self.emergency_response_times.append(elapsed_seconds)

    def step_sample(
        self,
        *,
        dt: float,
        sim_time: float,
        active_vehicles: int,
        waiting_vehicles: int,
        active_wait_sum: float,
        density_pct: float,
        mean_agent_reward: float,
        sample_chart_interval: float = 0.5,
    ) -> None:
        """Record a simulation tick sample and update chart histories periodically."""
        self.sim_time = sim_time
        self.sample_count += 1
        self.queue_sum += waiting_vehicles
        self.density_sum += density_pct
        self.congestion_veh_seconds += waiting_vehicles * dt

        if sim_time - self._last_chart_sample_t >= sample_chart_interval or self._last_chart_sample_t < 0:
            self._last_chart_sample_t = sim_time
            avg_wait = self.compute_average_waiting_time(active_vehicles, active_wait_sum)
            self.time_series.append(round(sim_time, 1))
            self.wait_series.append(round(avg_wait, 2))
            self.density_series.append(round(density_pct, 1))
            self.reward_series.append(round(mean_agent_reward, 2))
            self.passed_series.append(self.total_passed)
            self.queue_series.append(float(waiting_vehicles))

    def compute_average_waiting_time(self, active_vehicles: int, active_wait_sum: float) -> float:
        """Average cumulative waiting time (seconds) across all observed vehicles."""
        denom = self.completed_count + active_vehicles
        if denom <= 0:
            return 0.0
        return (self.completed_wait_sum + active_wait_sum) / denom

    def average_queue_length(self) -> float:
        if self.sample_count == 0:
            return 0.0
        return self.queue_sum / self.sample_count

    def average_congestion_pct(self) -> float:
        if self.sample_count == 0:
            return 0.0
        return self.density_sum / self.sample_count

    def average_emergency_response(self) -> Optional[float]:
        if not self.emergency_response_times:
            return None
        return sum(self.emergency_response_times) / len(self.emergency_response_times)

    def build_summary(self, mode_name: str, active_vehicles: int, active_wait_sum: float) -> ModeSummary:
        """Snapshot current metrics into an immutable ModeSummary."""
        return ModeSummary(
            mode_name=mode_name,
            duration_sim_s=round(self.sim_time, 1),
            total_vehicles_spawned=self.total_spawned,
            total_vehicles_passed=self.total_passed,
            avg_waiting_time_s=round(self.compute_average_waiting_time(active_vehicles, active_wait_sum), 2),
            avg_queue_length=round(self.average_queue_length(), 2),
            avg_emergency_response_s=(
                round(self.average_emergency_response(), 2)
                if self.average_emergency_response() is not None
                else None
            ),
            emergencies_cleared=len(self.emergency_response_times),
            avg_congestion_pct=round(self.average_congestion_pct(), 1),
            total_congestion_veh_s=round(self.congestion_veh_seconds, 1),
        )


@dataclass
class ComparisonReport:
    """Holds Mode A (Traditional) vs Mode B (AI) benchmark results from identical seeds."""

    seed: int
    density_label: str
    duration_s: float
    traditional: ModeSummary
    ai_control: ModeSummary
    timestamp_label: str = ""

    def improvement_pct(self, trad_val: Optional[float], ai_val: Optional[float], lower_is_better: bool = True) -> Optional[float]:
        """Compute percentage improvement without fabricating non-zero denominators."""
        if trad_val is None or ai_val is None or trad_val == 0:
            return None
        if lower_is_better:
            return round(((trad_val - ai_val) / abs(trad_val)) * 100.0, 1)
        return round(((ai_val - trad_val) / abs(trad_val)) * 100.0, 1)
