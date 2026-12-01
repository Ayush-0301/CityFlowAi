"""
simulation.py
-------------
Core multi-agent smart city traffic simulation engine for CityFlow AI.

Coordinates:
  - 4 connected TrafficSignalAgents in a 2x2 city grid
  - Deterministic/seeded vehicle & ambulance generation
  - Collision-free vehicle kinematics with safe gaps & red-light stopping
  - Emergency route pre-emption across intersections
  - Headless fast training episodes and identical-seed A/B comparisons
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from agent import DecisionLogEvent, TrafficSignalAgent
from metrics import ComparisonReport, MetricsTracker, ModeSummary
from q_learning import QLearningConfig
from traffic import (
    DENSITY_SPAWN_RATES,
    DIR_VEC,
    INTERSECTION_CENTERS,
    INTERSECTION_NAMES,
    RIGHT_TURN_NEXT,
    SPAWN_ENTRIES,
    VEHICLE_PALETTE,
    SpawnEntry,
    Vehicle,
    box_has_conflicting_vehicle,
    build_turn_plan,
    find_lead_gap,
    turn_pivot,
)

MODE_AI = "AI_CONTROL"
MODE_TRADITIONAL = "TRADITIONAL"


class CitySimulation:
    """
    Encapsulates the 4-intersection smart city simulation, agents, metrics,
    training loop helpers, and controlled A/B comparison runner.
    """

    PHYSICS_DT = 0.04          # Fixed 25 Hz physics substep for numerical stability
    MAX_ACTIVE_VEHICLES = 56   # Soft cap to keep roads realistic and readable

    def __init__(self, seed: int = 42, config: QLearningConfig | None = None) -> None:
        self.base_seed = seed
        self.rng = random.Random(seed)
        self.config = config or QLearningConfig()

        self.agents: List[TrafficSignalAgent] = [
            TrafficSignalAgent(agent_id=i, config=self.config, seed=seed + 100 + i)
            for i in range(4)
        ]

        self.mode: str = MODE_AI
        self.density_label: str = "Medium"
        self.learn_live: bool = True

        self.vehicles: List[Vehicle] = []
        self.next_vid: int = 1
        self.sim_time: float = 0.0
        self._spawn_accum: float = 0.0

        self.metrics = MetricsTracker()
        self.decision_logs: List[DecisionLogEvent] = []
        self.max_logs: int = 120

        # Active emergency state for UI banner & route visualization
        self.active_emergency_alert: Optional[str] = None
        self.last_emergency_clear_msg: Optional[str] = None
        self.training_episode_rewards: List[float] = []

    def set_mode(self, mode: str) -> None:
        if mode not in (MODE_AI, MODE_TRADITIONAL):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        label = "AI Multi-Agent Q-Learning" if mode == MODE_AI else "Traditional Fixed-Time"
        self._push_log(self.sim_time, -1, "info", f"Switched control mode to {label}.")

    def set_density(self, density_label: str) -> None:
        if density_label in DENSITY_SPAWN_RATES:
            self.density_label = density_label
            self._push_log(self.sim_time, -1, "info", f"Traffic density set to {density_label}.")

    def reset_simulation(self, reset_q_tables: bool = False, seed: int | None = None) -> None:
        """Reset vehicles, timers, and metrics. Optionally wipe Q-tables."""
        if seed is not None:
            self.base_seed = seed
        self.rng = random.Random(self.base_seed)
        self.vehicles.clear()
        self.next_vid = 1
        self.sim_time = 0.0
        self._spawn_accum = 0.0
        self.metrics.reset()
        self.decision_logs.clear()
        self.active_emergency_alert = None
        self.last_emergency_clear_msg = None

        for agent in self.agents:
            agent.reset_signal()
            if reset_q_tables:
                agent.q_controller.reset_learning()
        if reset_q_tables:
            self.training_episode_rewards.clear()

        # Seed initial ambient vehicles so the city starts alive immediately
        for _ in range(6):
            self._try_spawn_vehicle(is_emergency=False)

    def step(self, dt: float = PHYSICS_DT) -> None:
        """Advance the entire city simulation by `dt` seconds."""
        self.sim_time += dt

        # 1. Spawn ambient vehicles based on current traffic density
        spawn_rate = DENSITY_SPAWN_RATES.get(self.density_label, 1.25)
        self._spawn_accum += spawn_rate * dt
        while self._spawn_accum >= 1.0:
            self._spawn_accum -= 1.0
            if len(self.vehicles) < self.MAX_ACTIVE_VEHICLES:
                self._try_spawn_vehicle(is_emergency=False)

        # 2. Compute multi-agent emergency route pre-emption map
        routed_emerg_by_inter = self._compute_routed_emergency_axes()

        # 3. Each agent observes its local intersection
        for agent in self.agents:
            agent.observe(self.vehicles)

        # 4. Each agent runs Traditional or AI Q-Learning step
        for agent in self.agents:
            if self.mode == MODE_TRADITIONAL:
                ev = agent.step_traditional(dt, self.sim_time)
                if ev:
                    self._push_log(ev.sim_time, ev.agent_id, ev.category, ev.message)
            else:
                events = agent.step_ai(
                    dt=dt,
                    sim_time=self.sim_time,
                    all_agents=self.agents,
                    routed_emergency_axis=routed_emerg_by_inter.get(agent.agent_id),
                    explore=self.learn_live,
                    learn=self.learn_live,
                )
                for ev in events:
                    self._push_log(ev.sim_time, ev.agent_id, ev.category, ev.message)

        # 5. Update vehicle kinematics with safe gaps & signal compliance
        self._step_vehicles(dt)

        # 6. Update emergency banner state
        self._refresh_emergency_status()

        # 7. Record live metrics sample
        waiting_count = sum(1 for v in self.vehicles if v.is_waiting())
        active_wait_sum = sum(v.wait_time for v in self.vehicles)
        density_pct = min(100.0, (len(self.vehicles) / 36.0) * 100.0)
        mean_reward = float(np.mean([a.q_controller.last_reward for a in self.agents]))

        self.metrics.step_sample(
            dt=dt,
            sim_time=self.sim_time,
            active_vehicles=len(self.vehicles),
            waiting_vehicles=waiting_count,
            active_wait_sum=active_wait_sum,
            density_pct=density_pct,
            mean_agent_reward=mean_reward,
        )

    def spawn_emergency_vehicle(self) -> Optional[Vehicle]:
        """Spawn an ambulance on a clear entry lane and coordinate agents along its route."""
        v = self._try_spawn_vehicle(is_emergency=True, force=True)
        if v is None:
            return None

        route_names = " -> ".join(INTERSECTION_NAMES[iid] for iid, _ in v.route)
        self.active_emergency_alert = f"AMBULANCE #{v.vid} ACTIVE | Route: {route_names}"
        self._push_log(
            self.sim_time,
            -1,
            "emergency",
            f"EMERGENCY MODE: Ambulance #{v.vid} dispatched on route {route_names}.",
        )
        return v

    def _try_spawn_vehicle(self, is_emergency: bool = False, force: bool = False) -> Optional[Vehicle]:
        """Attempt to spawn a vehicle on a non-blocked boundary entry lane."""
        entries = list(SPAWN_ENTRIES)
        self.rng.shuffle(entries)

        chosen_entry: Optional[SpawnEntry] = None
        for entry in entries:
            if self._is_entry_clear(entry, min_dist=52.0 if not force else 34.0):
                chosen_entry = entry
                break

        if chosen_entry is None:
            return None

        if is_emergency:
            vtype = "ambulance"
            color = "#f8fafc"
            length = 26.0
            max_speed = 126.0
            turn_plan, route = build_turn_plan(
                chosen_entry.first_intersection,
                chosen_entry.direction,
                self.rng,
                force_straight=(self.rng.random() < 0.7),
            )
        else:
            vtype, color, length, base_speed = self.rng.choice(VEHICLE_PALETTE)
            max_speed = base_speed + self.rng.uniform(-4.0, 5.0)
            turn_plan, route = build_turn_plan(
                chosen_entry.first_intersection,
                chosen_entry.direction,
                self.rng,
                force_straight=False,
            )

        v = Vehicle(
            vid=self.next_vid,
            x=chosen_entry.x,
            y=chosen_entry.y,
            direction=chosen_entry.direction,
            color=color,
            vtype=vtype,
            length=length,
            width=12.0,
            max_speed=max_speed,
            is_emergency=is_emergency,
            speed=max_speed * 0.65,
            spawn_time=self.sim_time,
            turn_plan=turn_plan,
            route=route,
        )
        self.next_vid += 1
        self.vehicles.append(v)
        self.metrics.record_spawn(1)
        return v

    def _is_entry_clear(self, entry: SpawnEntry, min_dist: float) -> bool:
        for v in self.vehicles:
            if v.direction == entry.direction:
                dist = ((v.x - entry.x) ** 2 + (v.y - entry.y) ** 2) ** 0.5
                if dist < min_dist:
                    return False
        return True

    def _compute_routed_emergency_axes(self) -> Dict[int, str]:
        """
        Identify upcoming intersections on active ambulances' routes so
        multi-agent coordination pre-clears their green corridor.
        """
        routed: Dict[int, str] = {}
        for v in self.vehicles:
            if not v.is_emergency or v.cleared_route:
                continue
            for inter_id, axis in v.route:
                if inter_id not in v.passed_intersections and inter_id not in routed:
                    routed[inter_id] = axis
        return routed

    def _step_vehicles(self, dt: float) -> None:
        """Advance each vehicle safely without collisions or red-light violations."""
        surviving: List[Vehicle] = []

        for v in self.vehicles:
            dx, dy = DIR_VEC[v.direction]
            target_inter = v.current_target_intersection()

            # Compute maximum safe speed based on lead car + red/yellow signal
            must_stop = False
            stop_dist_limit = float("inf")

            # 1. Lead vehicle gap constraint
            lead_gap = find_lead_gap(v, self.vehicles)
            safe_gap = 11.0
            if lead_gap is not None:
                if lead_gap <= safe_gap:
                    must_stop = True
                    stop_dist_limit = min(stop_dist_limit, max(0.0, lead_gap - safe_gap))
                else:
                    braking_need = (v.speed ** 2) / (2.0 * v.decel) + safe_gap
                    if lead_gap <= braking_need:
                        must_stop = True

            # 2. Traffic light stop line & box clearance constraint
            if target_inter is not None:
                dist_stop = v.dist_to_intersection_stopline(target_inter)
                axis = "NS" if v.direction in ("N", "S") else "EW"
                signal = self.agents[target_inter].is_green_for_axis(axis)

                if dist_stop >= -1.5:
                    if signal == "RED":
                        braking_need = (v.speed ** 2) / (2.0 * v.decel) + 4.0
                        if dist_stop <= braking_need or dist_stop <= 14.0:
                            must_stop = True
                            stop_dist_limit = min(stop_dist_limit, max(0.0, dist_stop))
                    elif signal == "YELLOW":
                        braking_need = (v.speed ** 2) / (2.0 * v.decel) + 4.0
                        # Stop on yellow whenever safe before stop line
                        if dist_stop >= 6.0 and dist_stop <= braking_need + 6.0:
                            must_stop = True
                            stop_dist_limit = min(stop_dist_limit, max(0.0, dist_stop))
                    else:
                        # GREEN: ensure perpendicular vehicles are clear of the box before entering
                        if dist_stop <= 12.0 and box_has_conflicting_vehicle(target_inter, axis, self.vehicles, v.vid):
                            must_stop = True
                            stop_dist_limit = min(stop_dist_limit, max(0.0, dist_stop))

            # Update speed
            v.braking = must_stop
            if must_stop:
                v.speed = max(0.0, v.speed - v.decel * dt)
                if stop_dist_limit <= 0.5:
                    v.speed = 0.0
            else:
                v.speed = min(v.max_speed, v.speed + v.accel * dt)

            # Accumulate waiting time while stopped/queued
            if v.is_waiting():
                v.wait_time += dt

            # Compute displacement capped by hard stop limit so stop lines / gaps are never crossed
            move_dist = v.speed * dt
            if must_stop and stop_dist_limit < move_dist:
                move_dist = max(0.0, stop_dist_limit)
                if move_dist == 0.0:
                    v.speed = 0.0

            # Execute movement & conflict-free right turn if planned at target_inter
            if (
                move_dist > 0.0
                and target_inter is not None
                and target_inter not in v.turned_intersections
                and v.turn_plan.get(target_inter) == "RIGHT"
            ):
                px, py = turn_pivot(target_inter, v.direction)
                dist_pivot = (px - v.x) * dx + (py - v.y) * dy
                if 0.0 <= dist_pivot <= move_dist:
                    v.x = px
                    v.y = py
                    v.direction = RIGHT_TURN_NEXT[v.direction]
                    v.turned_intersections.add(target_inter)
                    rem = move_dist - dist_pivot
                    ndx, ndy = DIR_VEC[v.direction]
                    v.x += ndx * rem
                    v.y += ndy * rem
                else:
                    v.x += dx * move_dist
                    v.y += dy * move_dist
            else:
                v.x += dx * move_dist
                v.y += dy * move_dist

            # Check if vehicle just cleared any intersection
            for inter_id, (cx, cy) in enumerate(INTERSECTION_CENTERS):
                if inter_id in v.passed_intersections:
                    continue
                if v.direction in ("N", "S") and abs(v.x - cx) > 28.0:
                    continue
                if v.direction in ("E", "W") and abs(v.y - cy) > 28.0:
                    continue
                cdx, cdy = DIR_VEC[v.direction]
                rel = (cx - v.x) * cdx + (cy - v.y) * cdy
                if rel < -26.0:
                    v.passed_intersections.add(inter_id)
                    self.agents[inter_id].record_vehicle_passed(is_emergency=v.is_emergency)

            # Check emergency route completion
            if v.is_emergency and not v.cleared_route and v.route:
                if all(iid in v.passed_intersections for iid, _ in v.route):
                    v.cleared_route = True
                    elapsed = round(self.sim_time - v.spawn_time, 2)
                    v.emergency_clear_time = elapsed
                    self.metrics.record_emergency_cleared(elapsed)
                    self.last_emergency_clear_msg = f"Ambulance #{v.vid} cleared route in {elapsed:.2f}s"
                    self._push_log(
                        self.sim_time,
                        -1,
                        "emergency",
                        f"Emergency cleared! Ambulance #{v.vid} traversed all intersections in {elapsed:.2f}s.",
                    )

            if v.is_outside_world():
                emerg_elapsed = None
                if v.is_emergency and not v.cleared_route:
                    v.cleared_route = True
                    emerg_elapsed = round(self.sim_time - v.spawn_time, 2)
                self.metrics.record_vehicle_exit(
                    total_wait_time=v.wait_time,
                    is_emergency=v.is_emergency,
                    emergency_elapsed=emerg_elapsed,
                )
            else:
                surviving.append(v)

        self.vehicles = surviving

    def _refresh_emergency_status(self) -> None:
        active_ambs = [v for v in self.vehicles if v.is_emergency and not v.cleared_route]
        if active_ambs:
            v = active_ambs[0]
            elapsed = self.sim_time - v.spawn_time
            route_names = " -> ".join(INTERSECTION_NAMES[iid] for iid, _ in v.route)
            self.active_emergency_alert = f"AMBULANCE #{v.vid} | {route_names} | {elapsed:.1f}s"
        else:
            self.active_emergency_alert = None

    def _push_log(self, sim_time: float, agent_id: int, category: str, message: str) -> None:
        self.decision_logs.append(
            DecisionLogEvent(sim_time=sim_time, agent_id=agent_id, category=category, message=message)
        )
        if len(self.decision_logs) > self.max_logs:
            self.decision_logs = self.decision_logs[-self.max_logs :]

    def run_training_episode(self, episode_duration_s: float = 35.0, episode_seed: int | None = None) -> float:
        """
        Execute one complete fast headless Q-Learning training episode and decay epsilon.

        Returns:
            Mean cumulative episode reward across the 4 agents.
        """
        ep_seed = episode_seed if episode_seed is not None else self.base_seed + len(self.training_episode_rewards) * 17
        self.rng = random.Random(ep_seed)
        self.vehicles.clear()
        self.next_vid = 1
        self.sim_time = 0.0
        self._spawn_accum = 0.0
        self.mode = MODE_AI
        self.learn_live = True

        for agent in self.agents:
            agent.reset_signal()
            agent.q_controller.cumulative_reward = 0.0

        # Vary density slightly across episodes so agents generalize
        densities = ["Medium", "High", "Rush Hour"]
        saved_density = self.density_label
        self.density_label = densities[len(self.training_episode_rewards) % len(densities)]

        for _ in range(8):
            self._try_spawn_vehicle(is_emergency=False)

        steps = int(episode_duration_s / self.PHYSICS_DT)
        emerg_step = steps // 2
        for s in range(steps):
            if s == emerg_step:
                self._try_spawn_vehicle(is_emergency=True, force=True)
            self.step(self.PHYSICS_DT)

        self.density_label = saved_density

        ep_rewards = [a.q_controller.cumulative_reward for a in self.agents]
        mean_ep_reward = float(np.mean(ep_rewards))
        self.training_episode_rewards.append(round(mean_ep_reward, 2))
        for agent in self.agents:
            agent.q_controller.episode_rewards.append(round(agent.q_controller.cumulative_reward, 2))
            agent.q_controller.decay_epsilon()

        return mean_ep_reward

    def run_controlled_comparison(
        self,
        duration_s: float = 65.0,
        seed: int = 2026,
        density_label: str | None = None,
    ) -> ComparisonReport:
        """
        Run an apples-to-apples Mode A (Traditional) vs Mode B (AI Control) comparison
        using the EXACT same RNG seed, density, and emergency spawn timing.

        Does not overwrite the user's live simulation state or Q-tables; uses cloned
        read-only copies of the trained Q-tables for Mode B evaluation.
        """
        density = density_label or self.density_label

        def _simulate_mode(mode_name: str, q_tables: Optional[List[np.ndarray]]) -> ModeSummary:
            sim = CitySimulation(seed=seed, config=self.config)
            sim.mode = mode_name
            sim.density_label = density
            sim.learn_live = False  # Pure evaluation of learned policy in Mode B
            if q_tables is not None:
                for idx, tbl in enumerate(q_tables):
                    sim.agents[idx].q_controller.q_table = tbl.copy()
                    sim.agents[idx].q_controller.epsilon = 0.0

            sim.reset_simulation(reset_q_tables=False, seed=seed)
            total_steps = int(duration_s / sim.PHYSICS_DT)
            # Inject ambulances at identical timestamps in both runs
            emerg_steps = {int(total_steps * 0.28), int(total_steps * 0.65)}

            for step_idx in range(total_steps):
                if step_idx in emerg_steps:
                    sim.spawn_emergency_vehicle()
                sim.step(sim.PHYSICS_DT)

            active_wait_sum = sum(v.wait_time for v in sim.vehicles)
            label = "Traditional (Fixed)" if mode_name == MODE_TRADITIONAL else "AI (Q-Learning)"
            return sim.metrics.build_summary(label, len(sim.vehicles), active_wait_sum)

        trad_summary = _simulate_mode(MODE_TRADITIONAL, q_tables=None)
        trained_tables = [a.q_controller.q_table for a in self.agents]
        ai_summary = _simulate_mode(MODE_AI, q_tables=trained_tables)

        return ComparisonReport(
            seed=seed,
            density_label=density,
            duration_s=duration_s,
            traditional=trad_summary,
            ai_control=ai_summary,
        )
