"""
traffic.py
----------
2D Smart City road geometry, vehicle kinematics, safe following distances,
red-light enforcement, collision prevention, and ambulance routing.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# Logical world dimensions (canvas scales or renders directly at 760x640)
WORLD_W = 760
WORLD_H = 640

# 2x2 Smart City intersection centers
X_COLS = [230.0, 530.0]
Y_ROWS = [190.0, 450.0]

ROAD_WIDTH = 56.0
HALF_ROAD = ROAD_WIDTH / 2.0      # 28.0
LANE_OFFSET = 14.0                # Center of each directional lane
STOP_OFFSET = 38.0                # Distance from intersection center to stop line
BOX_CLEAR_MARGIN = 26.0           # Half-extent of intersection conflict box

INTERSECTION_CENTERS: List[Tuple[float, float]] = [
    (X_COLS[0], Y_ROWS[0]),  # 0: Agent 1 (North-West)
    (X_COLS[1], Y_ROWS[0]),  # 1: Agent 2 (North-East)
    (X_COLS[0], Y_ROWS[1]),  # 2: Agent 3 (South-West)
    (X_COLS[1], Y_ROWS[1]),  # 3: Agent 4 (South-East)
]

INTERSECTION_NAMES: Dict[int, str] = {
    0: "I1 (NW)",
    1: "I2 (NE)",
    2: "I3 (SW)",
    3: "I4 (SE)",
}

# Travel direction -> which approach side of an intersection the vehicle arrives from
APPROACH_FROM_TRAVEL: Dict[str, str] = {
    "S": "N",  # Moving South (+y) arrives from North road
    "N": "S",  # Moving North (-y) arrives from South road
    "E": "W",  # Moving East (+x) arrives from West road
    "W": "E",  # Moving West (-x) arrives from East road
}

# Travel direction unit vectors
DIR_VEC: Dict[str, Tuple[float, float]] = {
    "N": (0.0, -1.0),
    "S": (0.0, 1.0),
    "E": (1.0, 0.0),
    "W": (-1.0, 0.0),
}

# Conflict-free right turn mapping
RIGHT_TURN_NEXT: Dict[str, str] = {
    "S": "W",
    "W": "N",
    "N": "E",
    "E": "S",
}

VEHICLE_PALETTE: List[Tuple[str, str, float, float]] = [
    # (type_name, color_hex, length, max_speed)
    ("sedan", "#38bdf8", 22.0, 96.0),
    ("sedan", "#a78bfa", 22.0, 94.0),
    ("sedan", "#34d399", 22.0, 95.0),
    ("taxi", "#fbbf24", 22.0, 98.0),
    ("sports", "#fb7185", 21.0, 105.0),
    ("suv", "#60a5fa", 24.0, 90.0),
    ("bus", "#f97316", 28.0, 82.0),
]

DENSITY_SPAWN_RATES: Dict[str, float] = {
    "Low": 0.65,       # vehicles per second city-wide
    "Medium": 1.25,
    "High": 1.95,
    "Rush Hour": 2.65,
}


@dataclass
class SpawnEntry:
    """Boundary entry lane definition."""

    x: float
    y: float
    direction: str
    first_intersection: int


SPAWN_ENTRIES: List[SpawnEntry] = [
    SpawnEntry(X_COLS[0] - LANE_OFFSET, -22.0, "S", 0),            # Top-Left -> I1
    SpawnEntry(X_COLS[1] - LANE_OFFSET, -22.0, "S", 1),            # Top-Right -> I2
    SpawnEntry(X_COLS[0] + LANE_OFFSET, WORLD_H + 22.0, "N", 2),   # Bottom-Left -> I3
    SpawnEntry(X_COLS[1] + LANE_OFFSET, WORLD_H + 22.0, "N", 3),   # Bottom-Right -> I4
    SpawnEntry(-22.0, Y_ROWS[0] + LANE_OFFSET, "E", 0),            # Left-Top -> I1
    SpawnEntry(-22.0, Y_ROWS[1] + LANE_OFFSET, "E", 2),            # Left-Bottom -> I3
    SpawnEntry(WORLD_W + 22.0, Y_ROWS[0] - LANE_OFFSET, "W", 1),   # Right-Top -> I2
    SpawnEntry(WORLD_W + 22.0, Y_ROWS[1] - LANE_OFFSET, "W", 3),   # Right-Bottom -> I4
]


def lane_coordinate(intersection_id: int, direction: str) -> float:
    """Return fixed x (for N/S) or y (for E/W) coordinate for a lane at an intersection."""
    cx, cy = INTERSECTION_CENTERS[intersection_id]
    if direction == "S":
        return cx - LANE_OFFSET
    if direction == "N":
        return cx + LANE_OFFSET
    if direction == "E":
        return cy + LANE_OFFSET
    return cy - LANE_OFFSET


def turn_pivot(intersection_id: int, from_dir: str) -> Tuple[float, float]:
    """Exact pivot inside intersection box where a conflict-free right turn switches direction."""
    cx, cy = INTERSECTION_CENTERS[intersection_id]
    if from_dir == "S":
        return (cx - LANE_OFFSET, cy - LANE_OFFSET)
    if from_dir == "N":
        return (cx + LANE_OFFSET, cy + LANE_OFFSET)
    if from_dir == "E":
        return (cx - LANE_OFFSET, cy + LANE_OFFSET)
    return (cx + LANE_OFFSET, cy - LANE_OFFSET)


def next_intersection_along(current_id: int, direction: str) -> Optional[int]:
    """Return the downstream intersection ID along travel direction, or None if exiting city."""
    row = current_id // 2
    col = current_id % 2
    if direction == "E" and col == 0:
        return current_id + 1
    if direction == "W" and col == 1:
        return current_id - 1
    if direction == "S" and row == 0:
        return current_id + 2
    if direction == "N" and row == 1:
        return current_id - 2
    return None


def build_turn_plan(first_inter: int, start_dir: str, rng: random.Random, force_straight: bool = False) -> Tuple[Dict[int, str], List[Tuple[int, str]]]:
    """
    Generate a deterministic or randomized turn plan across the 2x2 grid.

    Returns:
        (turn_plan_by_intersection, ordered_route_steps[(intersection_id, axis_needed)])
    """
    plan: Dict[int, str] = {}
    route: List[Tuple[int, str]] = []

    curr_id: Optional[int] = first_inter
    curr_dir = start_dir
    visited: set[int] = set()

    while curr_id is not None and curr_id not in visited:
        visited.add(curr_id)
        axis = "NS" if curr_dir in ("N", "S") else "EW"
        route.append((curr_id, axis))

        do_turn = (not force_straight) and (rng.random() < 0.24)
        if do_turn:
            plan[curr_id] = "RIGHT"
            curr_dir = RIGHT_TURN_NEXT[curr_dir]
        else:
            plan[curr_id] = "STRAIGHT"
        curr_id = next_intersection_along(curr_id, curr_dir)

    return plan, route


@dataclass
class Vehicle:
    """Single simulated vehicle with safe braking, gap keeping, and waiting tracking."""

    vid: int
    x: float
    y: float
    direction: str
    color: str
    vtype: str
    length: float
    width: float
    max_speed: float
    is_emergency: bool = False
    speed: float = 0.0
    accel: float = 125.0
    decel: float = 270.0
    wait_time: float = 0.0
    spawn_time: float = 0.0
    cleared_route: bool = False
    emergency_clear_time: Optional[float] = None
    turn_plan: Dict[int, str] = field(default_factory=dict)
    route: List[Tuple[int, str]] = field(default_factory=list)
    turned_intersections: set[int] = field(default_factory=set)
    passed_intersections: set[int] = field(default_factory=set)
    braking: bool = False

    def forward_pos(self) -> float:
        """Signed scalar coordinate increasing in direction of travel."""
        if self.direction == "E":
            return self.x
        if self.direction == "W":
            return -self.x
        if self.direction == "S":
            return self.y
        return -self.y

    def lateral_pos(self) -> float:
        """Coordinate perpendicular to direction of travel."""
        return self.y if self.direction in ("E", "W") else self.x

    def is_waiting(self) -> bool:
        """True if vehicle is effectively stopped in a queue."""
        return self.speed < 8.0

    def is_outside_world(self) -> bool:
        margin = 36.0
        return (
            self.x < -margin
            or self.x > WORLD_W + margin
            or self.y < -margin
            or self.y > WORLD_H + margin
        )

    def current_target_intersection(self) -> Optional[int]:
        """Return the nearest upcoming intersection whose box has not been exited yet."""
        best_id: Optional[int] = None
        best_dist = float("inf")
        dx, dy = DIR_VEC[self.direction]

        for idx, (cx, cy) in enumerate(INTERSECTION_CENTERS):
            # Must be on this intersection's road axis
            if self.direction in ("N", "S") and abs(self.x - cx) > HALF_ROAD:
                continue
            if self.direction in ("E", "W") and abs(self.y - cy) > HALF_ROAD:
                continue

            # Forward signed distance from vehicle center to intersection exit edge
            rel = (cx - self.x) * dx + (cy - self.y) * dy
            if rel + HALF_ROAD > 0 and rel < best_dist:
                best_dist = rel
                best_id = idx
        return best_id

    def dist_to_intersection_stopline(self, inter_id: int) -> float:
        """Distance from vehicle front bumper to the intersection stop line (positive = before line)."""
        cx, cy = INTERSECTION_CENTERS[inter_id]
        dx, dy = DIR_VEC[self.direction]
        center_dist = (cx - self.x) * dx + (cy - self.y) * dy
        return center_dist - STOP_OFFSET - (self.length * 0.5)

    def inside_box(self, inter_id: int, margin: float = BOX_CLEAR_MARGIN) -> bool:
        cx, cy = INTERSECTION_CENTERS[inter_id]
        return abs(self.x - cx) <= margin and abs(self.y - cy) <= margin


def find_lead_gap(vehicle: Vehicle, all_vehicles: List[Vehicle]) -> Optional[float]:
    """
    Find the bumper-to-bumper gap to the closest blocking vehicle ahead in the same lane
    or merging just ahead inside an intersection.
    """
    min_gap: Optional[float] = None
    dx, dy = DIR_VEC[vehicle.direction]
    v_front = vehicle.forward_pos() + vehicle.length * 0.5
    v_lat = vehicle.lateral_pos()

    for other in all_vehicles:
        if other.vid == vehicle.vid:
            continue

        if other.direction == vehicle.direction:
            if abs(other.lateral_pos() - v_lat) > 10.0:
                continue
            o_rear = other.forward_pos() - other.length * 0.5
            gap = o_rear - v_front
            # Include small negative overlap protection so cars never pass through each other
            if gap > -vehicle.length * 0.6:
                if min_gap is None or gap < min_gap:
                    min_gap = gap
        else:
            # Check perpendicular/turning vehicles directly in front of our bumper
            rel_x = other.x - vehicle.x
            rel_y = other.y - vehicle.y
            fwd = rel_x * dx + rel_y * dy
            lat = abs(rel_x * dy - rel_y * dx)
            if 0.0 < fwd < 46.0 and lat < 15.0:
                gap = fwd - (vehicle.length * 0.5 + other.width * 0.6)
                if min_gap is None or gap < min_gap:
                    min_gap = gap

    return min_gap


def box_has_conflicting_vehicle(
    inter_id: int,
    axis: str,
    all_vehicles: List[Vehicle],
    exclude_vid: int,
) -> bool:
    """Return True if any vehicle on the perpendicular axis is still clearing the intersection box."""
    perp_dirs = ("E", "W") if axis == "NS" else ("N", "S")
    for other in all_vehicles:
        if other.vid == exclude_vid:
            continue
        if other.direction in perp_dirs and other.inside_box(inter_id, margin=BOX_CLEAR_MARGIN):
            return True
    return False
