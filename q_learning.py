"""
q_learning.py
-------------
Genuine Tabular Q-Learning engine for CityFlow AI traffic signal agents.

Implements the standard off-policy TD control update:
    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_{a'} Q(s', a') - Q(s, a)]

Each intersection agent owns an independent instance of QLearningController
with its own Q-table, epsilon-greedy exploration schedule, and learning curve.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# Discrete action space for each intersection agent
ACTION_SET_NS_GREEN = 0
ACTION_SET_EW_GREEN = 1
ACTION_EXTEND_GREEN = 2

ACTION_NAMES: Dict[int, str] = {
    ACTION_SET_NS_GREEN: "North-South GREEN",
    ACTION_SET_EW_GREEN: "East-West GREEN",
    ACTION_EXTEND_GREEN: "Extend Current GREEN",
}

ACTION_SHORT_NAMES: Dict[int, str] = {
    ACTION_SET_NS_GREEN: "NS GREEN",
    ACTION_SET_EW_GREEN: "EW GREEN",
    ACTION_EXTEND_GREEN: "EXTEND",
}


# State tuple:
# (north_bin, south_bin, east_bin, west_bin, phase_bin, emergency_bin, neighbor_bin)
StateTuple = Tuple[int, int, int, int, int, int, int]


@dataclass
class QLearningConfig:
    """Hyperparameters for tabular Q-Learning."""

    alpha: float = 0.18          # Learning rate
    gamma: float = 0.90          # Discount factor
    epsilon: float = 0.25        # Initial exploration probability
    epsilon_min: float = 0.04    # Minimum exploration floor
    epsilon_decay: float = 0.94  # Multiplicative decay per training episode


def bin_vehicle_count(count: int) -> int:
    """Discretize raw vehicle count on an approach road into 3 density levels."""
    if count <= 1:
        return 0  # Low
    if count <= 4:
        return 1  # Medium
    return 2      # High


class QLearningController:
    """
    Tabular Q-Learning controller for a single traffic signal intersection.

    State Dimensions (3 x 3 x 3 x 3 x 2 x 3 x 3 = 1,458 discrete states):
        - north_bin (0..2): traffic density on North approach
        - south_bin (0..2): traffic density on South approach
        - east_bin  (0..2): traffic density on East approach
        - west_bin  (0..2): traffic density on West approach
        - phase_bin (0..1): current green axis (0 = NS, 1 = EW)
        - emerg_bin (0..2): emergency presence (0 = None, 1 = NS, 2 = EW)
        - neighbor_bin (0..2): downstream neighbor congestion
            (0 = Balanced, 1 = NS downstream congested, 2 = EW downstream congested)

    Actions (3):
        - 0: Give green to North-South
        - 1: Give green to East-West
        - 2: Extend current green phase
    """

    STATE_SHAPE = (3, 3, 3, 3, 2, 3, 3)
    NUM_ACTIONS = 3

    def __init__(self, agent_id: int, config: QLearningConfig | None = None, seed: int | None = None) -> None:
        self.agent_id = agent_id
        self.config = config or QLearningConfig()
        self.alpha = self.config.alpha
        self.gamma = self.config.gamma
        self.epsilon = self.config.epsilon
        self.epsilon_min = self.config.epsilon_min
        self.epsilon_decay = self.config.epsilon_decay

        self.rng = random.Random(seed if seed is not None else 1000 + agent_id)
        # Initialize Q-table with zeros; shape = (3,3,3,3,2,3,3, 3)
        self.q_table: np.ndarray = np.zeros(self.STATE_SHAPE + (self.NUM_ACTIONS,), dtype=np.float64)

        self.total_updates: int = 0
        self.visited_states: set[StateTuple] = set()
        self.last_td_error: float = 0.0
        self.last_reward: float = 0.0
        self.cumulative_reward: float = 0.0
        self.episode_rewards: List[float] = []

    def get_q_values(self, state: StateTuple) -> np.ndarray:
        """Return the 3 action Q-values for the given discrete state."""
        return self.q_table[state]

    def select_action(self, state: StateTuple, explore: bool = True) -> Tuple[int, bool]:
        """
        Choose an action using an epsilon-greedy policy.

        Returns:
            (chosen_action, is_exploratory)
        """
        self.visited_states.add(state)
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.NUM_ACTIONS), True

        q_vals = self.q_table[state]
        max_q = float(np.max(q_vals))
        # Tie-break randomly among equal best actions to avoid static bias
        best_actions = [a for a in range(self.NUM_ACTIONS) if abs(float(q_vals[a]) - max_q) < 1e-9]
        if len(best_actions) == 1:
            return best_actions[0], False
        return self.rng.choice(best_actions), False

    def update(self, state: StateTuple, action: int, reward: float, next_state: StateTuple) -> Tuple[float, float, float]:
        """
        Apply the Bellman Q-Learning update:
            Q(s,a) = Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]

        Returns:
            (td_error, old_q, new_q)
        """
        self.visited_states.add(state)
        self.visited_states.add(next_state)

        old_q = float(self.q_table[state][action])
        max_next_q = float(np.max(self.q_table[next_state]))
        td_target = reward + self.gamma * max_next_q
        td_error = td_target - old_q
        new_q = old_q + self.alpha * td_error

        self.q_table[state][action] = new_q
        self.total_updates += 1
        self.last_td_error = td_error
        self.last_reward = reward
        self.cumulative_reward += reward
        return td_error, old_q, new_q

    def decay_epsilon(self) -> float:
        """Decay exploration rate after an episode while respecting epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def reset_learning(self, initial_epsilon: float | None = None) -> None:
        """Reset Q-table and learning counters."""
        self.q_table.fill(0.0)
        self.epsilon = self.config.epsilon if initial_epsilon is None else initial_epsilon
        self.total_updates = 0
        self.visited_states.clear()
        self.last_td_error = 0.0
        self.last_reward = 0.0
        self.cumulative_reward = 0.0
        self.episode_rewards.clear()

    def stats_summary(self) -> Dict[str, float | int]:
        """Return compact metrics summarizing the Q-table state."""
        nonzero_entries = int(np.count_nonzero(self.q_table))
        total_entries = int(self.q_table.size)
        return {
            "visited_states": len(self.visited_states),
            "total_states": int(np.prod(self.STATE_SHAPE)),
            "nonzero_entries": nonzero_entries,
            "total_entries": total_entries,
            "updates": self.total_updates,
            "epsilon": self.epsilon,
            "last_reward": self.last_reward,
            "last_td_error": self.last_td_error,
        }


def compute_step_reward(
    *,
    vehicles_passed: int,
    waiting_count: int,
    prev_waiting_count: int,
    total_wait_delta: float,
    max_vehicle_wait: float,
    switched_phase: bool,
    unnecessary_switch: bool,
    emergency_cleared: int,
    emergency_waiting_on_red: bool,
    downstream_spillback: bool,
) -> float:
    """
    Compute shaped reinforcement learning reward for an intersection decision interval.

    Reward components:
      + Throughput reward: clearing vehicles through the intersection
      + Congestion reduction reward: decreasing queued vehicles since last decision
      + Significant reward for clearing an emergency vehicle
      - Waiting penalty: proportional to waiting vehicles & accumulated wait time
      - Excessive wait penalty: extra quadratic-style penalty if any car waits > 12s
      - Unnecessary switching penalty: penalize flipping away from active flow unnecessarily
      - Spillback penalty: penalize feeding traffic into a congested neighbor
    """
    reward = 0.0

    # 1. Reward throughput & reducing total waiting / congestion
    reward += 2.2 * vehicles_passed
    queue_delta = prev_waiting_count - waiting_count
    reward += 1.4 * queue_delta
    reward -= 0.45 * waiting_count
    reward -= 0.15 * max(0.0, total_wait_delta)

    # 2. Penalize excessive single-vehicle waiting time
    if max_vehicle_wait > 10.0:
        reward -= 0.25 * (max_vehicle_wait - 10.0)

    # 3. Emergency priority shaping
    if emergency_cleared > 0:
        reward += 25.0 * emergency_cleared
    if emergency_waiting_on_red:
        reward -= 12.0

    # 4. Penalize unnecessary signal switching (wasted yellow clearance time)
    if switched_phase:
        reward -= 0.8
    if unnecessary_switch:
        reward -= 3.5

    # 5. Multi-agent neighbor congestion awareness (avoid pushing cars into full road)
    if downstream_spillback:
        reward -= 2.5

    return float(round(reward, 4))
