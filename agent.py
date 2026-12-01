"""
agent.py
--------
Autonomous Traffic Signal Agents for CityFlow AI.

Each intersection (0..3) has an independent TrafficSignalAgent that:
  1. Observes vehicle counts, waiting queues, and emergencies on its 4 roads.
  2. Exchanges congestion & emergency pre-emption info with neighbor agents.
  3. Runs either Traditional Fixed-Time Control (Mode A) or Q-Learning +
     Multi-Agent Coordination (Mode B).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from q_learning import (
    ACTION_EXTEND_GREEN,
    ACTION_NAMES,
    ACTION_SET_EW_GREEN,
    ACTION_SET_NS_GREEN,
    ACTION_SHORT_NAMES,
    QLearningConfig,
    QLearningController,
    StateTuple,
    bin_vehicle_count,
    compute_step_reward,
)
from traffic import (
    APPROACH_FROM_TRAVEL,
    INTERSECTION_CENTERS,
    INTERSECTION_NAMES,
    STOP_OFFSET,
    Vehicle,
)


# Signal phase constants
PHASE_NS_GREEN = "NS_GREEN"
PHASE_NS_YELLOW = "NS_YELLOW"
PHASE_EW_GREEN = "EW_GREEN"
PHASE_EW_YELLOW = "EW_YELLOW"

# 2x2 grid neighbor map: intersection_id -> {neighbor_direction: neighbor_id}
GRID_NEIGHBORS: Dict[int, Dict[str, int]] = {
    0: {"E": 1, "S": 2},
    1: {"W": 0, "S": 3},
    2: {"N": 0, "E": 3},
    3: {"N": 1, "W": 2},
}


@dataclass
class IntersectionObservation:
    """Local sensor snapshot for a single intersection."""

    approach_counts: Dict[str, int]
    waiting_counts: Dict[str, int]
    total_waiting: int
    total_wait_time: float
    max_vehicle_wait: float
    emergency_ns: bool
    emergency_ew: bool
    congestion_score: float


@dataclass
class DecisionLogEvent:
    """Structured event emitted by an agent for the live AI decision log."""

    sim_time: float
    agent_id: int
    category: str  # "info", "action", "coord", "emergency", "trad"
    message: str


class TrafficSignalAgent:
    """
    Autonomous multi-agent traffic signal controller for one intersection.
    Supports both MODE_TRADITIONAL (fixed timer) and MODE_AI (Q-Learning + coordination).
    """

    TRADITIONAL_GREEN_DURATION = 9.0
    TRADITIONAL_YELLOW_DURATION = 2.0

    AI_DECISION_INTERVAL = 1.4
    AI_MIN_GREEN = 2.6
    AI_YELLOW_DURATION = 1.6
    AI_MAX_GREEN_WITH_QUEUE = 15.0

    def __init__(self, agent_id: int, config: QLearningConfig | None = None, seed: int | None = None) -> None:
        self.agent_id = agent_id
        self.name = f"Agent {agent_id + 1}"
        self.label = INTERSECTION_NAMES[agent_id]
        self.q_controller = QLearningController(agent_id=agent_id, config=config, seed=seed)

        # Signal state
        self.phase: str = PHASE_NS_GREEN if agent_id % 2 == 0 else PHASE_EW_GREEN
        self.phase_timer: float = 0.0
        self.pending_next_phase: Optional[str] = None
        self.decision_timer: float = 0.0

        # Latest observation & coordination state
        self.last_obs = IntersectionObservation(
            approach_counts={"N": 0, "S": 0, "E": 0, "W": 0},
            waiting_counts={"N": 0, "S": 0, "E": 0, "W": 0},
            total_waiting=0,
            total_wait_time=0.0,
            max_vehicle_wait=0.0,
            emergency_ns=False,
            emergency_ew=False,
            congestion_score=0.0,
        )
        self.last_state: Optional[StateTuple] = None
        self.last_action: Optional[int] = None
        self.last_action_name: str = "NS GREEN"
        self.last_neighbor_note: str = "Balanced"
        self.emergency_override_axis: Optional[str] = None

        # Interval accumulators for RL reward calculation
        self._interval_passed: int = 0
        self._interval_emerg_cleared: int = 0
        self._prev_waiting_count: int = 0
        self._prev_wait_sum: float = 0.0
        self._last_logged_msg: str = ""
        self._last_log_time: float = -10.0

    def reset_signal(self) -> None:
        """Reset phase timers and interval accumulators (preserves learned Q-table)."""
        self.phase = PHASE_NS_GREEN if self.agent_id % 2 == 0 else PHASE_EW_GREEN
        self.phase_timer = 0.0
        self.pending_next_phase = None
        self.decision_timer = 0.0
        self.last_state = None
        self.last_action = None
        self.last_action_name = "NS GREEN" if self.phase == PHASE_NS_GREEN else "EW GREEN"
        self.last_neighbor_note = "Balanced"
        self.emergency_override_axis = None
        self._interval_passed = 0
        self._interval_emerg_cleared = 0
        self._prev_waiting_count = 0
        self._prev_wait_sum = 0.0
        self._last_logged_msg = ""
        self._last_log_time = -10.0

    def is_green_for_axis(self, axis: str) -> str:
        """Return 'GREEN', 'YELLOW', or 'RED' for axis ('NS' or 'EW')."""
        if axis == "NS":
            if self.phase == PHASE_NS_GREEN:
                return "GREEN"
            if self.phase == PHASE_NS_YELLOW:
                return "YELLOW"
            return "RED"
        else:
            if self.phase == PHASE_EW_GREEN:
                return "GREEN"
            if self.phase == PHASE_EW_YELLOW:
                return "YELLOW"
            return "RED"

    def current_axis(self) -> str:
        return "NS" if self.phase in (PHASE_NS_GREEN, PHASE_NS_YELLOW) else "EW"

    def record_vehicle_passed(self, is_emergency: bool = False) -> None:
        self._interval_passed += 1
        if is_emergency:
            self._interval_emerg_cleared += 1

    def observe(self, vehicles: List[Vehicle]) -> IntersectionObservation:
        """Inspect vehicles approaching this intersection within sensor range."""
        cx, cy = INTERSECTION_CENTERS[self.agent_id]
        approach_counts = {"N": 0, "S": 0, "E": 0, "W": 0}
        waiting_counts = {"N": 0, "S": 0, "E": 0, "W": 0}
        total_waiting = 0
        total_wait_time = 0.0
        max_wait = 0.0
        emerg_ns = False
        emerg_ew = False

        sensor_range = 195.0  # Detects cars on incoming road segment

        for v in vehicles:
            # Must be heading toward this intersection on its road axis
            if v.direction in ("N", "S") and abs(v.x - cx) > 28.0:
                continue
            if v.direction in ("E", "W") and abs(v.y - cy) > 28.0:
                continue

            dist_stop = v.dist_to_intersection_stopline(self.agent_id)
            if -6.0 <= dist_stop <= sensor_range:
                approach = APPROACH_FROM_TRAVEL[v.direction]
                approach_counts[approach] += 1
                total_wait_time += v.wait_time
                if v.wait_time > max_wait:
                    max_wait = v.wait_time
                if v.is_waiting():
                    waiting_counts[approach] += 1
                    total_waiting += 1
                if v.is_emergency:
                    if v.direction in ("N", "S"):
                        emerg_ns = True
                    else:
                        emerg_ew = True

        total_approaching = sum(approach_counts.values())
        congestion_score = min(1.0, (total_waiting * 0.7 + total_approaching * 0.3) / 10.0)

        self.last_obs = IntersectionObservation(
            approach_counts=approach_counts,
            waiting_counts=waiting_counts,
            total_waiting=total_waiting,
            total_wait_time=total_wait_time,
            max_vehicle_wait=max_wait,
            emergency_ns=emerg_ns,
            emergency_ew=emerg_ew,
            congestion_score=congestion_score,
        )
        return self.last_obs

    def compute_neighbor_pressure(
        self,
        all_agents: List["TrafficSignalAgent"],
        routed_emergency_axis: Optional[str],
    ) -> Tuple[int, Optional[str]]:
        """
        Exchange congestion information with neighboring agents.

        Returns:
            (neighbor_bin, optional_coordination_log)
            neighbor_bin:
              0 = Balanced
              1 = NS downstream neighbor road is congested (prefer EW or throttle NS)
              2 = EW downstream neighbor road is congested (prefer NS or throttle EW)
        """
        neighbors = GRID_NEIGHBORS[self.agent_id]
        ns_pressure = 0.0
        ew_pressure = 0.0
        note_parts: List[str] = []

        for direction, nid in neighbors.items():
            neighbor = all_agents[nid]
            # If we send cars in `direction` (e.g. "E"), they enter neighbor from opposite side ("W")
            opposite_approach = APPROACH_FROM_TRAVEL[direction]
            incoming_load = neighbor.last_obs.approach_counts[opposite_approach]
            incoming_wait = neighbor.last_obs.waiting_counts[opposite_approach]
            pressure = incoming_load + 0.5 * incoming_wait

            if direction in ("N", "S"):
                ns_pressure = max(ns_pressure, pressure)
                if pressure >= 4.5:
                    note_parts.append(f"{neighbor.name} {opposite_approach} heavy")
            else:
                ew_pressure = max(ew_pressure, pressure)
                if pressure >= 4.5:
                    note_parts.append(f"{neighbor.name} {opposite_approach} heavy")

        if routed_emergency_axis is not None:
            self.last_neighbor_note = f"EMERG ROUTE ({routed_emergency_axis})"
        elif note_parts:
            self.last_neighbor_note = note_parts[0]
        else:
            self.last_neighbor_note = "Balanced"

        if ns_pressure >= 4.5 and ns_pressure > ew_pressure + 1.0:
            return 1, f"{self.name} detected congestion in neighboring NS corridor."
        if ew_pressure >= 4.5 and ew_pressure > ns_pressure + 1.0:
            return 2, f"{self.name} detected congestion in neighboring EW corridor."
        return 0, None

    def build_state(self, neighbor_bin: int, routed_emergency_axis: Optional[str]) -> StateTuple:
        """Build the 7-tuple discrete state for Q-Learning."""
        obs = self.last_obs
        n_bin = bin_vehicle_count(obs.approach_counts["N"])
        s_bin = bin_vehicle_count(obs.approach_counts["S"])
        e_bin = bin_vehicle_count(obs.approach_counts["E"])
        w_bin = bin_vehicle_count(obs.approach_counts["W"])
        phase_bin = 0 if self.current_axis() == "NS" else 1

        if obs.emergency_ns or routed_emergency_axis == "NS":
            emerg_bin = 1
        elif obs.emergency_ew or routed_emergency_axis == "EW":
            emerg_bin = 2
        else:
            emerg_bin = 0

        return (n_bin, s_bin, e_bin, w_bin, phase_bin, emerg_bin, neighbor_bin)

    def _request_axis(self, target_axis: str, yellow_duration: float) -> bool:
        """Switch to target_axis ('NS' or 'EW'), inserting yellow clearance if changing axes."""
        if self.phase in (PHASE_NS_YELLOW, PHASE_EW_YELLOW):
            return False

        if target_axis == "NS":
            if self.phase == PHASE_NS_GREEN:
                return False
            self.phase = PHASE_NS_YELLOW
            self.phase_timer = 0.0
            self.pending_next_phase = PHASE_NS_GREEN
            return True
        else:
            if self.phase == PHASE_EW_GREEN:
                return False
            self.phase = PHASE_EW_YELLOW
            self.phase_timer = 0.0
            self.pending_next_phase = PHASE_EW_GREEN
            return True

    def step_traditional(self, dt: float, sim_time: float) -> Optional[DecisionLogEvent]:
        """Advance fixed-time traditional signal controller (Mode A)."""
        self.phase_timer += dt
        self.emergency_override_axis = None

        if self.phase == PHASE_NS_GREEN:
            self.last_action_name = "FIXED NS"
            if self.phase_timer >= self.TRADITIONAL_GREEN_DURATION:
                self.phase = PHASE_NS_YELLOW
                self.phase_timer = 0.0
                self.pending_next_phase = PHASE_EW_GREEN
                return self._maybe_log(sim_time, "trad", f"{self.name} fixed timer -> NS YELLOW")
        elif self.phase == PHASE_NS_YELLOW:
            if self.phase_timer >= self.TRADITIONAL_YELLOW_DURATION:
                self.phase = PHASE_EW_GREEN
                self.phase_timer = 0.0
                self.pending_next_phase = None
                self.last_action_name = "FIXED EW"
                return self._maybe_log(sim_time, "trad", f"{self.name} fixed timer -> EW GREEN")
        elif self.phase == PHASE_EW_GREEN:
            self.last_action_name = "FIXED EW"
            if self.phase_timer >= self.TRADITIONAL_GREEN_DURATION:
                self.phase = PHASE_EW_YELLOW
                self.phase_timer = 0.0
                self.pending_next_phase = PHASE_NS_GREEN
                return self._maybe_log(sim_time, "trad", f"{self.name} fixed timer -> EW YELLOW")
        elif self.phase == PHASE_EW_YELLOW:
            if self.phase_timer >= self.TRADITIONAL_YELLOW_DURATION:
                self.phase = PHASE_NS_GREEN
                self.phase_timer = 0.0
                self.pending_next_phase = None
                self.last_action_name = "FIXED NS"
                return self._maybe_log(sim_time, "trad", f"{self.name} fixed timer -> NS GREEN")
        return None

    def step_ai(
        self,
        dt: float,
        sim_time: float,
        all_agents: List["TrafficSignalAgent"],
        routed_emergency_axis: Optional[str],
        explore: bool = True,
        learn: bool = True,
    ) -> List[DecisionLogEvent]:
        """Advance Q-Learning + multi-agent coordinated controller (Mode B)."""
        events: List[DecisionLogEvent] = []
        self.phase_timer += dt
        self.decision_timer += dt

        # Handle ongoing YELLOW clearance transition
        if self.phase in (PHASE_NS_YELLOW, PHASE_EW_YELLOW):
            if self.phase_timer >= self.AI_YELLOW_DURATION:
                self.phase = self.pending_next_phase or (
                    PHASE_EW_GREEN if self.phase == PHASE_NS_YELLOW else PHASE_NS_GREEN
                )
                self.pending_next_phase = None
                self.phase_timer = 0.0
                self.decision_timer = 0.0
            return events

        # Determine active emergency priority axis (local sensor or multi-agent route broadcast)
        obs = self.last_obs
        emerg_axis: Optional[str] = None
        if obs.emergency_ns:
            emerg_axis = "NS"
        elif obs.emergency_ew:
            emerg_axis = "EW"
        elif routed_emergency_axis is not None:
            emerg_axis = routed_emergency_axis

        self.emergency_override_axis = emerg_axis

        # Immediate emergency pre-emption if opposing axis is green (respect brief 0.8s safety hold)
        if emerg_axis is not None and emerg_axis != self.current_axis() and self.phase_timer >= 0.8:
            neighbor_bin, _ = self.compute_neighbor_pressure(all_agents, routed_emergency_axis)
            curr_state = self.build_state(neighbor_bin, routed_emergency_axis)
            if learn and self.last_state is not None and self.last_action is not None:
                r = self._compute_interval_reward(neighbor_bin, switched=False, unnecessary=False)
                self.q_controller.update(self.last_state, self.last_action, r, curr_state)

            target_action = ACTION_SET_NS_GREEN if emerg_axis == "NS" else ACTION_SET_EW_GREEN
            self._request_axis(emerg_axis, self.AI_YELLOW_DURATION)
            self.last_state = curr_state
            self.last_action = target_action
            self.last_action_name = f"EMERG {emerg_axis}"
            self.decision_timer = 0.0
            ev = self._maybe_log(
                sim_time,
                "emergency",
                f"Emergency detected! {self.name} prioritizing {emerg_axis} GREEN.",
                cooldown=2.0,
            )
            if ev:
                events.append(ev)
            return events

        # Standard periodic Q-learning decision step
        if self.decision_timer < self.AI_DECISION_INTERVAL:
            return events
        self.decision_timer = 0.0

        neighbor_bin, coord_msg = self.compute_neighbor_pressure(all_agents, routed_emergency_axis)
        curr_state = self.build_state(neighbor_bin, routed_emergency_axis)

        # Compute reward & update Q-table for previous decision
        if learn and self.last_state is not None and self.last_action is not None:
            switched = (
                (self.last_action == ACTION_SET_NS_GREEN and self.last_state[4] == 1)
                or (self.last_action == ACTION_SET_EW_GREEN and self.last_state[4] == 0)
            )
            unnecessary = self._was_unnecessary_switch(self.last_state, self.last_action)
            reward = self._compute_interval_reward(
                neighbor_bin=neighbor_bin,
                switched=switched,
                unnecessary=unnecessary,
            )
            self.q_controller.update(self.last_state, self.last_action, reward, curr_state)

        # Select next action
        if emerg_axis is not None:
            action = ACTION_SET_NS_GREEN if emerg_axis == "NS" else ACTION_SET_EW_GREEN
            was_explore = False
        else:
            action, was_explore = self.q_controller.select_action(curr_state, explore=explore)

            # Enforce minimum green stability & anti-starvation cap
            curr_axis = self.current_axis()
            ns_load = obs.approach_counts["N"] + obs.approach_counts["S"]
            ew_load = obs.approach_counts["E"] + obs.approach_counts["W"]
            opp_load = ew_load if curr_axis == "NS" else ns_load

            if self.phase_timer < self.AI_MIN_GREEN:
                action = ACTION_EXTEND_GREEN
            elif self.phase_timer >= self.AI_MAX_GREEN_WITH_QUEUE and opp_load > 0:
                action = ACTION_SET_EW_GREEN if curr_axis == "NS" else ACTION_SET_NS_GREEN

        # Execute chosen action
        switched_now = False
        if action == ACTION_SET_NS_GREEN:
            switched_now = self._request_axis("NS", self.AI_YELLOW_DURATION)
        elif action == ACTION_SET_EW_GREEN:
            switched_now = self._request_axis("EW", self.AI_YELLOW_DURATION)
        # ACTION_EXTEND_GREEN keeps current phase

        self.last_state = curr_state
        self.last_action = action
        self.last_action_name = ACTION_SHORT_NAMES[action]

        # Generate real, factual log events
        if coord_msg:
            ev = self._maybe_log(sim_time, "coord", coord_msg, cooldown=5.0)
            if ev:
                events.append(ev)

        if switched_now:
            heaviest_dir = max(obs.approach_counts, key=lambda k: obs.approach_counts[k])
            if obs.approach_counts[heaviest_dir] >= 3:
                ev1 = self._maybe_log(
                    sim_time,
                    "info",
                    f"{self.name} detected heavy traffic on {self._dir_word(heaviest_dir)} road ({obs.approach_counts[heaviest_dir]} vehicles).",
                    cooldown=4.0,
                )
                if ev1:
                    events.append(ev1)
            mode_tag = " [explore]" if was_explore else ""
            ev2 = self._maybe_log(
                sim_time,
                "action",
                f"{self.name} selected {ACTION_NAMES[action]}{mode_tag}.",
                cooldown=1.5,
            )
            if ev2:
                events.append(ev2)

        return events

    def _compute_interval_reward(self, neighbor_bin: int, switched: bool, unnecessary: bool) -> float:
        obs = self.last_obs
        wait_delta = obs.total_wait_time - self._prev_wait_sum

        curr_axis = self.current_axis()
        emerg_on_red = (
            (obs.emergency_ns and curr_axis != "NS")
            or (obs.emergency_ew and curr_axis != "EW")
        )
        downstream_spillback = (
            (curr_axis == "NS" and neighbor_bin == 1)
            or (curr_axis == "EW" and neighbor_bin == 2)
        )

        reward = compute_step_reward(
            vehicles_passed=self._interval_passed,
            waiting_count=obs.total_waiting,
            prev_waiting_count=self._prev_waiting_count,
            total_wait_delta=wait_delta,
            max_vehicle_wait=obs.max_vehicle_wait,
            switched_phase=switched,
            unnecessary_switch=unnecessary,
            emergency_cleared=self._interval_emerg_cleared,
            emergency_waiting_on_red=emerg_on_red,
            downstream_spillback=downstream_spillback,
        )

        self._interval_passed = 0
        self._interval_emerg_cleared = 0
        self._prev_waiting_count = obs.total_waiting
        self._prev_wait_sum = obs.total_wait_time
        return reward

    @staticmethod
    def _was_unnecessary_switch(prev_state: StateTuple, prev_action: int) -> bool:
        n_b, s_b, e_b, w_b, phase_b, emerg_b, _ = prev_state
        if emerg_b != 0:
            return False
        ns_b = n_b + s_b
        ew_b = e_b + w_b
        if prev_action == ACTION_SET_EW_GREEN and phase_b == 0 and ns_b > 0 and ew_b == 0:
            return True
        if prev_action == ACTION_SET_NS_GREEN and phase_b == 1 and ew_b > 0 and ns_b == 0:
            return True
        return False

    @staticmethod
    def _dir_word(code: str) -> str:
        return {"N": "North", "S": "South", "E": "East", "W": "West"}[code]

    def _maybe_log(
        self,
        sim_time: float,
        category: str,
        message: str,
        cooldown: float = 3.0,
    ) -> Optional[DecisionLogEvent]:
        if message == self._last_logged_msg and (sim_time - self._last_log_time) < cooldown * 2:
            return None
        if (sim_time - self._last_log_time) < cooldown and category not in ("emergency", "action"):
            return None
        self._last_logged_msg = message
        self._last_log_time = sim_time
        return DecisionLogEvent(sim_time=sim_time, agent_id=self.agent_id, category=category, message=message)
