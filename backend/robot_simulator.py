"""Robot state machine and the discrete-time simulation that drives it.

A robot is always in one of two physical situations: standing at a department
node, or part-way along a corridor. Movement is integrated in small time
steps, so position changes continuously and the robot never jumps between
departments.

The robot travels at the same physical speed on every open corridor. Corridor
congestion affects route selection, not the robot's movement speed. Shorter
corridors therefore take proportionally less time to cross.

Blocked corridors
    * Before entering a corridor the robot checks that it is open. If it is
      closed the robot stops at the node.
    * If the corridor closes while the robot is inside it, the robot stops,
      reverses to the node it came from and continues from there.
    * With replanning enabled a new route is computed from the current
      location and validated before the robot moves again. If no route exists
      the robot waits and tries again whenever the map changes.
    * With replanning disabled (baseline) the robot keeps its original route
      and waits for the corridor to reopen.

The Simulation class owns a list of robots. The dashboard uses one robot by
default, but nothing in the dispatch logic assumes a single vehicle.
"""

from __future__ import annotations

import heapq
import itertools
import random
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Optional

from .hospital_graph import DEFAULT_HOME, HospitalGraph, RoutePlan
from .scheduler import PRIORITY_LABELS, DeliveryTask, Scheduler, parse_priority


class RobotState(str, Enum):
    IDLE = "Standby"
    TO_PICKUP = "Travelling to pickup"
    LOADING = "Collecting delivery"
    TO_DROPOFF = "Travelling to destination"
    UNLOADING = "Handing over delivery"
    RETURNING = "Returning to standby"
    WAITING = "Waiting for an open route"
    CHARGING = "Charging at dock"


MOVING_STATES = (RobotState.TO_PICKUP, RobotState.TO_DROPOFF, RobotState.RETURNING)


@dataclass
class SimConfig:
    # Decision making
    policy: str = "priority"  # "priority" or "fifo"
    alpha: float = 1.5  # congestion weight used by the route planner
    beta: float = 0.01  # waiting weight used by the scheduler (per second)
    replanning: bool = True  # recompute the route when a corridor is blocked
    reoptimise: bool = True  # switch route when congestion changes enough
    reoptimise_gain: float = 0.10  # minimum relative saving before switching
    return_to_dock: bool = True
    home: str = DEFAULT_HOME
    # Robot physics
    robot_speed: float = 1.2  # metres per second in an empty corridor
    congestion_slowdown: float = 1.5  # retained for old configs; not applied to motion
    service_time: float = 8.0  # seconds to load or unload
    replan_stop_time: float = 3.0  # safety pause after an unexpected stop
    # Battery model (first-order: traction energy is proportional to distance)
    battery_capacity_wh: float = 500.0
    energy_per_metre_wh: float = 1.0
    battery_reserve_fraction: float = 0.15
    battery_low_fraction: float = 0.30
    charging_rate_wh_per_second: float = 12.5
    service_energy_wh: float = 2.0  # per loading or unloading operation
    # Environment
    congestion_drift: bool = False
    drift_interval: float = 30.0
    drift_sigma: float = 0.05
    random_disruptions: bool = False
    disruption_rate: float = 0.5  # expected blockages per simulated minute
    disruption_min: float = 45.0
    disruption_max: float = 150.0

    def __post_init__(self) -> None:
        if self.battery_capacity_wh <= 0:
            raise ValueError("Battery capacity must be greater than zero.")
        if self.energy_per_metre_wh < 0 or self.service_energy_wh < 0:
            raise ValueError("Energy-use values cannot be negative.")
        if self.charging_rate_wh_per_second <= 0:
            raise ValueError("Charging rate must be greater than zero.")
        if not 0 <= self.battery_reserve_fraction < self.battery_low_fraction <= 1:
            raise ValueError("Battery thresholds must satisfy 0 ≤ reserve < low ≤ 1.")

    @classmethod
    def proposed(cls, **overrides) -> "SimConfig":
        """Priority scheduling, congestion-sensitive routing, dynamic replanning."""
        return cls(**overrides)

    @classmethod
    def baseline(cls, **overrides) -> "SimConfig":
        """FIFO scheduling, shortest-distance routing, no replanning."""
        values = dict(policy="fifo", alpha=0.0, replanning=False, reoptimise=False)
        values.update(overrides)
        return cls(**values)


@dataclass
class Robot:
    id: str
    node: str  # node the robot is at, or the node it last left
    home: str
    state: RobotState = RobotState.IDLE
    edge_to: Optional[str] = None  # set while the robot is inside a corridor
    edge_progress: float = 0.0  # metres travelled along the current corridor
    route: list[str] = field(default_factory=list)  # remaining nodes; route[0] is the anchor
    target: Optional[str] = None
    task: Optional[DeliveryTask] = None
    hold_remaining: float = 0.0
    hold_reason: str = ""
    retreating: bool = False
    resume_state: Optional[RobotState] = None
    recovery_started: Optional[float] = None
    recovery_info: dict = field(default_factory=dict)
    seen_version: int = -1
    leg_done: float = 0.0
    total_distance: float = 0.0
    deliveries_completed: int = 0
    battery_wh: float = 500.0
    energy_consumed_wh: float = 0.0
    energy_charged_wh: float = 0.0
    needs_charge: bool = False
    waiting_for_corridor: Optional[tuple[str, str]] = None

    @property
    def battery_percent(self) -> float:
        return 100.0 * self.battery_wh / max(1e-9, self._battery_capacity_wh)

    # Set by Simulation at construction and kept with the robot for display.
    _battery_capacity_wh: float = field(default=500.0, repr=False)

    @property
    def anchor(self) -> str:
        """The next node the robot will physically stand on."""
        return self.edge_to if self.edge_to is not None else self.node

    @property
    def status_text(self) -> str:
        if self.hold_reason == "replan" and self.hold_remaining > 0:
            return "Stopped, replanning"
        if self.retreating:
            return "Reversing out of blocked corridor"
        if self.waiting_for_corridor:
            a, b = self.waiting_for_corridor
            return f"Waiting for corridor {a} – {b}"
        return self.state.value


@dataclass
class LogEvent:
    seq: int
    sim_time: float
    wall_time: str
    category: str
    message: str
    robot_id: Optional[str] = None
    task_id: Optional[int] = None
    detail: str = ""


Recorder = Callable[[str, dict], None]


def corridor_name(a: str, b: str) -> str:
    return f"{a} – {b}"


class Simulation:
    """Hospital, robots, task queue and clock."""

    def __init__(
        self,
        graph: Optional[HospitalGraph] = None,
        config: Optional[SimConfig] = None,
        num_robots: int = 1,
        seed: Optional[int] = None,
        recorder: Optional[Recorder] = None,
    ) -> None:
        self.graph = graph or HospitalGraph.default()
        self.config = config or SimConfig()
        if self.config.home not in self.graph.graph:
            self.config.home = self.graph.departments()[0]
        self.clock = 0.0
        self.tasks: dict[int, DeliveryTask] = {}
        self.events: list[LogEvent] = []
        self.disruptions: list[dict] = []
        self.replan_records: list[dict] = []
        self.robots = [
            Robot(
                id=f"R{i + 1}",
                node=self.config.home,
                home=self.config.home,
                battery_wh=self.config.battery_capacity_wh,
                _battery_capacity_wh=self.config.battery_capacity_wh,
            )
            for i in range(max(1, int(num_robots)))
        ]
        # Each undirected corridor can be occupied by one robot at a time.
        self._corridor_reservations: dict[tuple[str, str], str] = {}
        # Ordered by the time each robot first requested the corridor.
        self._corridor_wait_queues: dict[tuple[str, str], list[str]] = {}
        self.env_rng = random.Random(seed)
        self._recorder = recorder
        self._task_ids = itertools.count(1)
        self._event_ids = itertools.count(1)
        self._disruption_ids = itertools.count(1)
        self._agenda: list[tuple[float, int, str, tuple]] = []
        self._agenda_ids = itertools.count(1)
        self._deferred: set[int] = set()
        self._last_drift = 0.0
        self._log("SYSTEM", f"Simulation started with {len(self.robots)} robot(s) docked at {self.config.home}.")

    # ----------------------------------------------------------------- helpers

    @property
    def scheduler(self) -> Scheduler:
        return Scheduler(self.config.policy, self.config.beta)

    @staticmethod
    def _corridor_key(a: str, b: str) -> tuple[str, str]:
        """Canonical key for an undirected corridor, irrespective of travel direction."""
        return (a, b) if a <= b else (b, a)

    def reservation_owner(self, a: str, b: str) -> Optional[str]:
        return self._corridor_reservations.get(self._corridor_key(a, b))

    def _clear_corridor_wait(self, robot: Robot) -> None:
        """Remove a robot from its FIFO queue, if it is no longer waiting there."""
        edge = robot.waiting_for_corridor
        if edge is None:
            return
        key = self._corridor_key(*edge)
        queue = self._corridor_wait_queues.get(key, [])
        if robot.id in queue:
            queue.remove(robot.id)
        if not queue:
            self._corridor_wait_queues.pop(key, None)
        robot.waiting_for_corridor = None

    def _reserve_corridor(self, robot: Robot, a: str, b: str) -> bool:
        """Acquire a free corridor only if this robot is first in its wait queue."""
        key = self._corridor_key(a, b)
        owner = self._corridor_reservations.get(key)
        if owner is not None and owner != robot.id:
            return False
        queue = self._corridor_wait_queues.get(key, [])
        if queue and queue[0] != robot.id:
            return False
        self._corridor_reservations[key] = robot.id
        if queue and queue[0] == robot.id:
            queue.pop(0)
            if not queue:
                self._corridor_wait_queues.pop(key, None)
        if robot.waiting_for_corridor is not None and self._corridor_key(*robot.waiting_for_corridor) == key:
            robot.waiting_for_corridor = None
        return True

    def _release_corridor(self, robot: Robot, a: str, b: str) -> None:
        key = self._corridor_key(a, b)
        if self._corridor_reservations.get(key) == robot.id:
            del self._corridor_reservations[key]

    def _wait_for_corridor(self, robot: Robot, a: str, b: str, now: float, owner: Optional[str]) -> None:
        key = self._corridor_key(a, b)
        if robot.waiting_for_corridor is not None and self._corridor_key(*robot.waiting_for_corridor) != key:
            self._clear_corridor_wait(robot)
        queue = self._corridor_wait_queues.setdefault(key, [])
        if robot.id not in queue:
            queue.append(robot.id)
        queue_position = queue.index(robot.id) + 1
        if robot.state != RobotState.WAITING:
            robot.resume_state = robot.state
        robot.waiting_for_corridor = (a, b)
        robot.state = RobotState.WAITING
        if owner is not None and owner != robot.id:
            detail = f"{owner} currently holds it; FIFO queue position {queue_position}."
        else:
            detail = f"FIFO queue position {queue_position}."
        self._log(
            "TRAFFIC",
            f"{robot.id} is waiting at {a} for corridor {corridor_name(a, b)}; {detail}",
            now=now,
            robot=robot,
            task=robot.task,
        )

    def _mission_energy_required(self, robot: Robot, task: DeliveryTask) -> Optional[float]:
        """Energy budget for pickup, delivery, return to dock, and safety reserve."""
        alpha = self.config.alpha
        to_pickup = self.graph.plan_route(robot.anchor, task.pickup, alpha)
        delivery = self.graph.plan_route(task.pickup, task.dropoff, alpha)
        to_dock = self.graph.plan_route(task.dropoff, robot.home, alpha)
        if to_pickup is None or delivery is None or to_dock is None:
            return None
        remaining_edge = 0.0
        if robot.edge_to is not None and self.graph.has_corridor(robot.node, robot.edge_to):
            remaining_edge = max(
                0.0,
                self.graph.distance(robot.node, robot.edge_to) - robot.edge_progress,
            )
        travel = remaining_edge + to_pickup.distance + delivery.distance + to_dock.distance
        return (
            travel * self.config.energy_per_metre_wh
            + 2.0 * self.config.service_energy_wh
            + self.config.battery_capacity_wh * self.config.battery_reserve_fraction
        )

    def _consume_energy(self, robot: Robot, energy_wh: float, reason: str, now: Optional[float] = None) -> None:
        if energy_wh <= 0:
            return
        before = robot.battery_wh
        used = min(before, float(energy_wh))
        robot.battery_wh = max(0.0, before - used)
        robot.energy_consumed_wh += used
        low_mark = self.config.battery_capacity_wh * self.config.battery_low_fraction
        if before > low_mark >= robot.battery_wh:
            self._log(
                "BATTERY",
                f"{robot.id} crossed the low-battery threshold ({robot.battery_percent:.0f}%).",
                now=now,
                robot=robot,
                task=robot.task,
                detail=f"Used {used:.1f} Wh for {reason}.",
            )

    def _start_charging(self, robot: Robot, now: float, reason: str = "battery reserve") -> None:
        """Send an idle robot to its dock, then charge it; never interrupt a task."""
        if robot.task is not None:
            return
        self._clear_corridor_wait(robot)
        robot.needs_charge = True
        robot.target = robot.home
        if robot.edge_to is None and robot.node == robot.home:
            robot.route = []
            if robot.battery_wh >= self.config.battery_capacity_wh - 1e-9:
                robot.battery_wh = self.config.battery_capacity_wh
                robot.needs_charge = False
                robot.state = RobotState.IDLE
                robot.target = None
                return
            robot.target = None
            if robot.state != RobotState.CHARGING:
                robot.state = RobotState.CHARGING
                self._log(
                    "BATTERY",
                    f"{robot.id} started charging at {robot.home} ({robot.battery_percent:.0f}%).",
                    now=now,
                    robot=robot,
                    detail=reason,
                )
            return

        plan = self.graph.plan_route(robot.anchor, robot.home, self.config.alpha)
        if plan is None:
            robot.state = RobotState.RETURNING
            robot.resume_state = RobotState.RETURNING
            robot.route = [robot.anchor]
            self._enter_waiting(robot, now, f"no open route to charging dock {robot.home}")
            return
        robot.state = RobotState.RETURNING
        robot.target = robot.home
        self._set_route(robot, plan, now, "to charge", f"Returning to dock to recharge ({reason}).")
        self._log(
            "BATTERY",
            f"{robot.id} is returning to {robot.home} to recharge ({robot.battery_percent:.0f}%).",
            now=now,
            robot=robot,
            detail=reason,
        )

    def _emit(self, kind: str, payload: dict) -> None:
        if self._recorder is not None:
            self._recorder(kind, payload)

    def _log(self, category, message, now=None, robot=None, task=None, detail="") -> LogEvent:
        event = LogEvent(
            seq=next(self._event_ids),
            sim_time=self.clock if now is None else now,
            wall_time=datetime.now().isoformat(timespec="seconds"),
            category=category,
            message=message,
            robot_id=robot.id if robot else None,
            task_id=task.id if task else None,
            detail=detail,
        )
        self.events.append(event)
        self._emit("event", event.__dict__)
        return event

    def log_note(self, category: str, message: str, detail: str = "", task: Optional[DeliveryTask] = None) -> None:
        """Entry point for other modules (the agent, the dashboard) to add log lines."""
        self._log(category, message, task=task, detail=detail)

    def _save_task(self, task: DeliveryTask) -> None:
        self._emit("task", task.as_record(self.clock))

    # ------------------------------------------------------------------- tasks

    def submit_task(
        self,
        pickup: str,
        dropoff: str,
        priority=2,
        item: str = "medical supplies",
        source: str = "manual",
        request_text: str = "",
    ) -> DeliveryTask:
        """Validate and queue a delivery. Raises ValueError on bad input."""
        start = self.graph.resolve(pickup)
        end = self.graph.resolve(dropoff)
        if start is None:
            raise ValueError(f"Unknown pickup department '{pickup}'.")
        if end is None:
            raise ValueError(f"Unknown destination department '{dropoff}'.")
        if start == end:
            raise ValueError("Pickup and destination must be different departments.")
        level = parse_priority(priority)
        if level is None:
            raise ValueError(f"Priority '{priority}' is not valid. Use High, Medium or Low.")
        item = " ".join(str(item or "").split())[:80] or "medical supplies"

        task = DeliveryTask(
            id=next(self._task_ids),
            pickup=start,
            dropoff=end,
            item=item,
            priority=level,
            created_at=self.clock,
            source=source,
            request_text=str(request_text or "")[:300],
        )
        self.tasks[task.id] = task
        # Give each newly submitted delivery its own randomized traffic snapshot.
        # Exactly 1–4 open corridors (bounded by the map size) are heavily
        # congested; the rest receive low background traffic. This avoids the
        # old static congestion values while keeping congestion route-specific.
        self.randomize_congestion_for_request(task.id)
        self._log(
            "REQUEST",
            f"Task #{task.id} received: {item} from {start} to {end}.",
            task=task,
            detail=f"Source: {source}. Original text: {task.request_text}" if task.request_text else f"Source: {source}.",
        )
        self._log(
            "PRIORITY",
            f"Task #{task.id} assigned {task.priority_label} priority (P = {level}).",
            task=task,
        )
        self._save_task(task)
        return task

    def cancel_task(self, task_id: int) -> bool:
        task = self.tasks.get(task_id)
        if task is None or task.status != "pending":
            return False
        task.status = "cancelled"
        self._log("REQUEST", f"Task #{task.id} cancelled by the operator.", task=task)
        self._save_task(task)
        return True

    def pending_tasks(self) -> list[DeliveryTask]:
        return [t for t in self.tasks.values() if t.status == "pending"]

    def active_tasks(self) -> list[DeliveryTask]:
        return [t for t in self.tasks.values() if t.status in ("assigned", "in_transit")]

    def completed_tasks(self) -> list[DeliveryTask]:
        return [t for t in self.tasks.values() if t.status == "completed"]

    def is_quiet(self) -> bool:
        """True when no task is open and every robot is in standby."""
        if self.pending_tasks() or self.active_tasks():
            return False
        return all(r.state == RobotState.IDLE for r in self.robots)

    # ------------------------------------------------------------- environment

    def block_corridor(self, a: str, b: str, cause: str = "operator", duration: Optional[float] = None) -> bool:
        if not self.graph.set_blocked(a, b, True):
            return False
        record = {
            "disruption_id": next(self._disruption_ids),
            "a": a,
            "b": b,
            "cause": cause,
            "blocked_at": self.clock,
            "cleared_at": None,
        }
        self.disruptions.append(record)
        self._emit("disruption", dict(record))
        text = f"Corridor {corridor_name(a, b)} blocked ({cause})."
        if duration:
            text += f" Expected to clear in about {duration:.0f} s."
            self.schedule(self.clock + duration, "unblock", a, b, "cleared")
        self._log("DISRUPTION", text)
        return True

    def unblock_corridor(self, a: str, b: str, cause: str = "operator") -> bool:
        if not self.graph.has_corridor(a, b) or not self.graph.set_blocked(a, b, False):
            return False
        for record in reversed(self.disruptions):
            if {record["a"], record["b"]} == {a, b} and record["cleared_at"] is None:
                record["cleared_at"] = self.clock
                self._emit("disruption", dict(record))
                break
        self._log("DISRUPTION", f"Corridor {corridor_name(a, b)} reopened ({cause}).")
        return True

    def set_congestion(self, a: str, b: str, value: float) -> None:
        before = self.graph.congestion(a, b)
        self.graph.set_congestion(a, b, value)
        after = self.graph.congestion(a, b)
        if abs(after - before) > 1e-9:
            self._log(
                "ENVIRONMENT",
                f"Congestion on {corridor_name(a, b)} changed from {before:.0%} to {after:.0%}.",
            )

    def randomize_congestion_for_request(self, task_id: int) -> list[tuple[str, str, float]]:
        """Randomize the shared corridor traffic snapshot for a new request.

        A random 1–4 corridors are assigned substantial congestion. Every other
        corridor receives low background traffic, so the number of congested
        corridors is bounded and repeatable under a seeded simulation.
        """
        corridors = self.graph.corridors()
        if not corridors:
            return []

        open_corridors = [c for c in corridors if not c["blocked"]]
        candidates = open_corridors or corridors
        congested_count = self.env_rng.randint(1, min(4, len(candidates)))
        selected = self.env_rng.sample(candidates, congested_count)
        selected_keys = {frozenset((c["a"], c["b"])) for c in selected}
        changed: list[tuple[str, str, float]] = []

        for corridor in corridors:
            a, b = corridor["a"], corridor["b"]
            if frozenset((a, b)) in selected_keys:
                value = self.env_rng.uniform(0.60, 0.95)
            else:
                value = self.env_rng.uniform(0.02, 0.35)
            self.graph.set_congestion(a, b, value)
            changed.append((a, b, value))

        summary = ", ".join(
            f"{corridor_name(a, b)} {value:.0%}"
            for a, b, value in changed
            if frozenset((a, b)) in selected_keys
        )
        self._log(
            "ENVIRONMENT",
            f"Traffic randomized for request #{task_id}: {congested_count} of {len(candidates)} "
            f"available corridors congested ({summary}).",
            task=self.tasks.get(task_id),
            detail="Congestion values on other corridors were reset to low, randomized background traffic.",
        )
        return changed

    def trigger_random_disruption(self, duration: Optional[float] = None, cause: str = "random disruption"):
        """Close one random open corridor without cutting any department off."""
        candidates = [
            (c["a"], c["b"])
            for c in self.graph.corridors()
            if not c["blocked"] and self.graph.keeps_network_connected(c["a"], c["b"])
        ]
        if not candidates:
            return None
        a, b = self.env_rng.choice(candidates)
        if duration is None:
            duration = self.env_rng.uniform(self.config.disruption_min, self.config.disruption_max)
        self.block_corridor(a, b, cause=cause, duration=duration)
        return a, b

    def schedule(self, at: float, action: str, *args) -> None:
        """Queue a future action: 'block', 'unblock' or 'submit'."""
        heapq.heappush(self._agenda, (at, next(self._agenda_ids), action, args))

    def has_scheduled(self, action: str) -> bool:
        return any(entry[2] == action for entry in self._agenda)

    def _run_agenda(self) -> None:
        while self._agenda and self._agenda[0][0] <= self.clock + 1e-9:
            _, _, action, args = heapq.heappop(self._agenda)
            if action == "block":
                self.block_corridor(*args)
            elif action == "unblock":
                self.unblock_corridor(*args)
            elif action == "submit":
                self.submit_task(**args[0])

    def _environment_tick(self, dt: float) -> None:
        cfg = self.config
        if cfg.congestion_drift and self.clock - self._last_drift >= cfg.drift_interval:
            self._last_drift = self.clock
            self.graph.drift_congestion(self.env_rng, cfg.drift_sigma)
        if cfg.random_disruptions:
            if self.env_rng.random() < cfg.disruption_rate * dt / 60.0:
                self.trigger_random_disruption()

    # -------------------------------------------------------------------- time

    def step(self, dt: float) -> None:
        """Advance the simulation by dt seconds."""
        if dt <= 0:
            return
        self.clock += dt
        self._run_agenda()
        self._environment_tick(dt)
        for robot in self.robots:
            self._advance(robot, dt)
        self._dispatch(self.clock)

    def run_until(self, end_time: float, dt: float = 0.5, stop_when_quiet: bool = False) -> None:
        while self.clock < end_time - 1e-9:
            self.step(min(dt, end_time - self.clock))
            if stop_when_quiet and self.is_quiet() and not self.has_scheduled("submit"):
                break

    # ---------------------------------------------------------------- dispatch

    def _dispatch(self, now: float) -> None:
        pending = self.pending_tasks()
        if not pending:
            return
        low_mark = self.config.battery_capacity_wh * self.config.battery_low_fraction
        free = [
            r for r in self.robots
            if r.task is None
            and r.state not in (RobotState.LOADING, RobotState.UNLOADING, RobotState.CHARGING)
            and not r.needs_charge
        ]
        for robot in list(free):
            if robot.battery_wh <= low_mark + 1e-9:
                self._start_charging(robot, now, "at or below the low-battery threshold")
                free.remove(robot)
        if not free:
            return

        scheduler = self.scheduler
        ranked = scheduler.rank(pending, now)
        alpha = self.config.alpha
        for scored in ranked:
            if not free:
                break
            task = scored.task
            if task.status != "pending":
                continue
            delivery_leg = self.graph.plan_route(task.pickup, task.dropoff, alpha)
            best: Optional[tuple[Robot, RoutePlan]] = None
            route_possible = False
            energy_blocked = False
            if delivery_leg is not None:
                for robot in free:
                    plan = self.graph.plan_route(robot.anchor, task.pickup, alpha)
                    need = self._mission_energy_required(robot, task)
                    if plan is None or need is None:
                        continue
                    route_possible = True
                    if robot.battery_wh + 1e-9 < need:
                        energy_blocked = True
                        continue
                    if best is None or plan.cost < best[1].cost:
                        best = (robot, plan)
            if best is None or delivery_leg is None:
                if task.id not in self._deferred:
                    self._deferred.add(task.id)
                    if route_possible and energy_blocked:
                        message = (
                            f"Task #{task.id} deferred: no free robot has enough battery for the "
                            "pickup, delivery, return to dock and safety reserve."
                        )
                        category = "BATTERY"
                    else:
                        message = (
                            f"Task #{task.id} deferred: no open route currently links the robot, "
                            f"{task.pickup} and {task.dropoff}."
                        )
                        category = "SCHEDULING"
                    self._log(category, message, now=now, task=task)
                continue
            self._deferred.discard(task.id)
            robot, plan = best
            free.remove(robot)
            self._assign(robot, task, plan, scheduler.explain(scored, ranked), ranked, now)

        # If pending work is routable but a remaining free robot cannot safely
        # complete any job and return with its reserve, send it to charge.
        pending_now = self.pending_tasks()
        for robot in list(free):
            has_routable_task = False
            has_affordable_task = False
            for task in pending_now:
                if self.graph.plan_route(task.pickup, task.dropoff, alpha) is None:
                    continue
                need = self._mission_energy_required(robot, task)
                if need is None:
                    continue
                has_routable_task = True
                if robot.battery_wh + 1e-9 >= need:
                    has_affordable_task = True
                    break
            if has_routable_task and not has_affordable_task:
                self._start_charging(robot, now, "insufficient charge for any pending delivery")
                free.remove(robot)

    def _assign(self, robot, task, plan, reason, ranked, now) -> None:
        self._clear_corridor_wait(robot)
        task.status = "assigned"
        task.assigned_at = now
        task.robot_id = robot.id
        # Path log starts at the node the robot stands on; if it is mid-corridor
        # the first entry is added when it reaches the next node.
        task.route_taken = [robot.node] if robot.edge_to is None else []
        robot.task = task
        robot.state = RobotState.TO_PICKUP
        robot.resume_state = None
        robot.target = task.pickup
        table = "; ".join(
            f"#{s.task.id} {s.task.priority_label} waited {s.waiting:.0f}s score {s.score:.2f}" for s in ranked[:8]
        )
        self._log(
            "SCHEDULING",
            f"{robot.id} takes task #{task.id} ({task.item}, {task.pickup} to {task.dropoff}). {reason}",
            now=now,
            robot=robot,
            task=task,
            detail=f"Policy: {self.config.policy}. Queue at decision time: {table}",
        )
        self._begin_leg(robot, plan, now, "to pickup")
        self._save_task(task)

    # ------------------------------------------------------------------ routes

    def _route_reason(self, source: str, target: str, plan: RoutePlan) -> str:
        alpha = self.config.alpha
        blocked = self.graph.blocked_corridors()
        note = ""
        if blocked:
            note = " Blocked corridors excluded: " + ", ".join(corridor_name(a, b) for a, b in blocked) + "."
        if plan.hops == 0:
            return "Already at this department."
        if alpha <= 0:
            return f"Shortest open path by distance (Dijkstra), {plan.distance:.0f} m." + note
        shortest = self.graph.plan_route(source, target, 0.0)
        if shortest is not None and shortest.nodes != plan.nodes:
            shortest_cost = self.graph.route_cost(shortest.nodes, alpha)
            return (
                f"Lowest congestion-weighted cost {plan.cost:.1f} (α = {alpha:g}). The shortest path by "
                f"distance, {shortest.describe()} ({shortest.distance:.0f} m), would cost {shortest_cost:.1f} "
                f"because of congestion." + note
            )
        return (
            f"The shortest path by distance is also the cheapest after congestion weighting "
            f"(cost {plan.cost:.1f}, α = {alpha:g})." + note
        )

    def _set_route(self, robot: Robot, plan: RoutePlan, now: float, purpose: str, reason: str) -> None:
        ok, problem = self.graph.validate_route(plan.nodes)
        if not ok:  # defensive: the planner should never return an invalid route
            raise RuntimeError(f"Planner produced an invalid route: {problem}")
        robot.route = list(plan.nodes)
        robot.seen_version = self.graph.version
        self._emit(
            "route",
            {
                "sim_time": now,
                "robot_id": robot.id,
                "task_id": robot.task.id if robot.task else None,
                "purpose": purpose,
                "origin": plan.nodes[0],
                "destination": plan.nodes[-1],
                "path": list(plan.nodes),
                "distance": plan.distance,
                "cost": plan.cost,
                "alpha": self.config.alpha,
                "reason": reason,
            },
        )

    def _begin_leg(self, robot: Robot, plan: RoutePlan, now: float, purpose: str) -> None:
        reason = self._route_reason(plan.nodes[0], plan.nodes[-1], plan)
        robot.leg_done = 0.0
        self._set_route(robot, plan, now, purpose, reason)
        if plan.hops > 0:
            self._log(
                "ROUTE",
                f"{robot.id} route {purpose}: {plan.describe()} ({plan.distance:.0f} m). {reason}",
                now=now,
                robot=robot,
                task=robot.task,
            )

    def remaining_distance(self, robot: Robot) -> float:
        total = 0.0
        if robot.edge_to is not None and self.graph.has_corridor(robot.node, robot.edge_to):
            total += max(0.0, self.graph.distance(robot.node, robot.edge_to) - robot.edge_progress)
        try:
            total += self.graph.route_distance(robot.route)
        except KeyError:
            pass
        return total

    def robot_position(self, robot: Robot) -> tuple[float, float]:
        x0, y0 = self.graph.position(robot.node)
        if robot.edge_to is None or not self.graph.has_corridor(robot.node, robot.edge_to):
            return x0, y0
        x1, y1 = self.graph.position(robot.edge_to)
        length = self.graph.distance(robot.node, robot.edge_to)
        f = 0.0 if length <= 0 else min(1.0, robot.edge_progress / length)
        return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f

    def location_text(self, robot: Robot) -> str:
        if robot.edge_to is None:
            return f"At {robot.node}"
        length = self.graph.distance(robot.node, robot.edge_to) if self.graph.has_corridor(robot.node, robot.edge_to) else 0
        return f"{robot.node} → {robot.edge_to} ({robot.edge_progress:.0f} of {length:.0f} m)"

    # ---------------------------------------------------------------- movement

    def _advance(self, robot: Robot, dt: float) -> None:
        remaining = dt
        for _ in range(200):  # several things can happen inside one time step
            if remaining <= 1e-9:
                break
            now = self.clock - remaining

            if robot.hold_remaining > 0:
                used = min(remaining, robot.hold_remaining)
                robot.hold_remaining -= used
                remaining -= used
                if robot.hold_remaining > 1e-9:
                    break
                robot.hold_remaining = 0.0
                self._hold_complete(robot, self.clock - remaining)
                continue

            if robot.state == RobotState.CHARGING:
                deficit = max(0.0, self.config.battery_capacity_wh - robot.battery_wh)
                charge = min(deficit, self.config.charging_rate_wh_per_second * remaining)
                robot.battery_wh = min(self.config.battery_capacity_wh, robot.battery_wh + charge)
                robot.energy_charged_wh += charge
                if robot.battery_wh >= self.config.battery_capacity_wh - 1e-9:
                    robot.battery_wh = self.config.battery_capacity_wh
                    robot.needs_charge = False
                    robot.state = RobotState.IDLE
                    robot.target = None
                    robot.hold_reason = ""
                    seconds_to_full = charge / self.config.charging_rate_wh_per_second
                    remaining = max(0.0, remaining - seconds_to_full)
                    self._log(
                        "BATTERY",
                        f"{robot.id} finished charging at {robot.home} (100%).",
                        now=now + seconds_to_full,
                        robot=robot,
                        detail=f"Added {charge:.1f} Wh during this charge session.",
                    )
                    continue
                break

            if robot.state == RobotState.WAITING:
                if not self._try_resume(robot, now):
                    break
                continue

            if robot.state not in MOVING_STATES:
                break

            if robot.seen_version != self.graph.version:
                robot.seen_version = self.graph.version
                if not robot.retreating:
                    self._check_route_ahead(robot, now)
                continue

            if robot.edge_to is None:
                if robot.node == robot.target:
                    self._arrive(robot, now)
                    continue
                if len(robot.route) < 2:
                    self._enter_waiting(robot, now, "it has no valid route")
                    continue
                nxt = robot.route[1]
                # Safety check: never enter a corridor that is closed or missing.
                if not self.graph.has_corridor(robot.node, nxt) or self.graph.is_blocked(robot.node, nxt):
                    self._blocked_at_node(robot, nxt, now)
                    continue
                owner = self.reservation_owner(robot.node, nxt)
                if owner is not None and owner != robot.id:
                    self._wait_for_corridor(robot, robot.node, nxt, now, owner)
                    break
                if not self._reserve_corridor(robot, robot.node, nxt):
                    key = self._corridor_key(robot.node, nxt)
                    queue = self._corridor_wait_queues.get(key, [])
                    ahead = queue[0] if queue and queue[0] != robot.id else None
                    self._wait_for_corridor(robot, robot.node, nxt, now, owner or ahead)
                    break
                robot.edge_to = nxt
                robot.edge_progress = 0.0
                robot.route.pop(0)
                self._close_recovery(robot, now)
                self._emit(
                    "movement",
                    {
                        "sim_time": now,
                        "robot_id": robot.id,
                        "event": "depart",
                        "from_node": robot.node,
                        "to_node": nxt,
                        "distance": self.graph.distance(robot.node, nxt),
                        "task_id": robot.task.id if robot.task else None,
                    },
                )

            u, v = robot.node, robot.edge_to
            if not self.graph.has_corridor(u, v):
                # The corridor was deleted from the map; stay at the last node.
                self._release_corridor(robot, u, v)
                robot.edge_to, robot.edge_progress, robot.retreating = None, 0.0, False
                robot.route = [u]
                self._enter_waiting(robot, now, f"corridor {corridor_name(u, v)} was removed from the map")
                continue
            if self.graph.is_blocked(u, v) and not robot.retreating:
                self._blocked_on_edge(robot, now)
                continue

            length = self.graph.distance(u, v)
            speed = self.config.robot_speed
            need = max(0.0, length - robot.edge_progress)
            reach = speed * remaining
            if reach >= need:
                remaining -= need / speed if speed > 0 else remaining
                self._add_distance(robot, need)
                was_retreat = robot.retreating
                self._release_corridor(robot, u, v)
                robot.node, robot.edge_to, robot.edge_progress, robot.retreating = v, None, 0.0, False
                self._node_reached(robot, u, self.clock - remaining, was_retreat)
            else:
                robot.edge_progress += reach
                self._add_distance(robot, reach)
                remaining = 0.0

    def _add_distance(self, robot: Robot, metres: float) -> None:
        robot.total_distance += metres
        robot.leg_done += metres
        if robot.task is not None:
            robot.task.distance += metres
        self._consume_energy(
            robot,
            metres * self.config.energy_per_metre_wh,
            "movement",
        )

    def _node_reached(self, robot: Robot, came_from: str, now: float, was_retreat: bool) -> None:
        if robot.task is not None:
            taken = robot.task.route_taken
            if not taken or taken[-1] != robot.node:  # reversing returns to a node already listed
                taken.append(robot.node)
        self._emit(
            "movement",
            {
                "sim_time": now,
                "robot_id": robot.id,
                "event": "retreat" if was_retreat else "arrive",
                "from_node": came_from,
                "to_node": robot.node,
                "distance": self.graph.distance(came_from, robot.node),
                "task_id": robot.task.id if robot.task else None,
            },
        )
        if was_retreat and robot.node != robot.target and len(robot.route) < 2:
            self._enter_waiting(robot, now, "no alternative route is open")

    def _start_hold(self, robot: Robot, seconds: float, reason: str, now: float) -> None:
        robot.hold_reason = reason
        if seconds <= 0:
            self._hold_complete(robot, now)
        else:
            robot.hold_remaining = seconds

    def _arrive(self, robot: Robot, now: float) -> None:
        task = robot.task
        if robot.state == RobotState.TO_PICKUP and task is not None:
            robot.state = RobotState.LOADING
            self._log("DELIVERY", f"{robot.id} arrived at {robot.node} and is collecting {task.item} (task #{task.id}).", now=now, robot=robot, task=task)
            self._start_hold(robot, self.config.service_time, "load", now)
        elif robot.state == RobotState.TO_DROPOFF and task is not None:
            robot.state = RobotState.UNLOADING
            self._log("DELIVERY", f"{robot.id} arrived at {robot.node} and is handing over task #{task.id}.", now=now, robot=robot, task=task)
            self._start_hold(robot, self.config.service_time, "unload", now)
        else:
            robot.target = None
            robot.route = []
            if robot.node == robot.home and robot.needs_charge and robot.battery_wh < self.config.battery_capacity_wh - 1e-9:
                self._start_charging(robot, now, "arrived at charging dock")
            else:
                robot.state = RobotState.IDLE
                robot.needs_charge = False
                self._log("MOVEMENT", f"{robot.id} is back at {robot.node} and on standby.", now=now, robot=robot)

    def _hold_complete(self, robot: Robot, now: float) -> None:
        reason, robot.hold_reason = robot.hold_reason, ""
        if reason in ("load", "unload"):
            self._consume_energy(robot, self.config.service_energy_wh, reason, now=now)
        task = robot.task
        if reason == "load" and task is not None:
            task.status = "in_transit"
            task.picked_up_at = now
            robot.state = RobotState.TO_DROPOFF
            robot.target = task.dropoff
            self._save_task(task)
            plan = self.graph.plan_route(robot.node, task.dropoff, self.config.alpha)
            if plan is None:
                robot.route = [robot.node]
                self._enter_waiting(robot, now, f"no open route to {task.dropoff}")
            else:
                self._begin_leg(robot, plan, now, "to destination")
        elif reason == "unload" and task is not None:
            task.status = "completed"
            task.completed_at = now
            robot.task = None
            robot.deliveries_completed += 1
            self._log(
                "DELIVERY",
                f"Task #{task.id} completed at {task.dropoff}: {task.delivery_time:.0f} s after the request, "
                f"{task.distance:.0f} m travelled, {task.replans} replan(s).",
                now=now,
                robot=robot,
                task=task,
                detail="Path taken: " + " → ".join(task.route_taken),
            )
            self._save_task(task)
            robot.state = RobotState.IDLE
            robot.target = None
            robot.route = [robot.node]
            self._dispatch(now)
            if robot.task is None:
                self._go_home(robot, now)
        # reason == "replan": nothing to do, the robot resumes on its new route

    def _go_home(self, robot: Robot, now: float) -> None:
        if robot.needs_charge and robot.target == robot.home and robot.state in (
            RobotState.RETURNING, RobotState.CHARGING, RobotState.WAITING
        ):
            return
        low_mark = self.config.battery_capacity_wh * self.config.battery_low_fraction
        must_charge = robot.needs_charge or robot.battery_wh <= low_mark + 1e-9
        if not self.config.return_to_dock and not must_charge:
            if robot.edge_to is None:
                robot.state = RobotState.IDLE
            return
        if robot.home not in self.graph.graph:
            robot.state = RobotState.WAITING
            robot.resume_state = RobotState.RETURNING
            robot.target = robot.home
            self._log("BATTERY", f"{robot.id} cannot reach a charging dock; {robot.home} is not on the map.", now=now, robot=robot)
            return
        robot.needs_charge = True
        if robot.anchor == robot.home:
            self._start_charging(robot, now, "idle at charging dock")
            return
        plan = self.graph.plan_route(robot.anchor, robot.home, self.config.alpha)
        if plan is None:
            robot.state = RobotState.WAITING
            robot.resume_state = RobotState.RETURNING
            robot.target = robot.home
            self._log("BATTERY", f"{robot.id} is waiting for an open route to charging dock {robot.home}.", now=now, robot=robot)
            return
        robot.state = RobotState.RETURNING
        robot.target = robot.home
        reason = "battery reserve" if must_charge else "no tasks waiting"
        self._log("MOVEMENT", f"{robot.id} returns to {robot.home} ({reason}).", now=now, robot=robot)
        self._begin_leg(robot, plan, now, "to charge" if must_charge else "to standby")

    # ------------------------------------------------------ disruption handling

    def _open_recovery(self, robot: Robot, now: float, kind: str, edge: tuple[str, str]) -> None:
        if robot.recovery_started is None:
            robot.recovery_started = now
            robot.recovery_info = {
                "kind": kind,
                "blocked_a": edge[0],
                "blocked_b": edge[1],
                "old_route": list(robot.route),
                "detected_at": now,
            }

    def _record_replan(self, robot: Robot, now: float, info: dict, recovery: float, outcome: str) -> None:
        record = {
            "sim_time": info.get("detected_at", now),
            "robot_id": robot.id,
            "task_id": robot.task.id if robot.task else None,
            "kind": info.get("kind", ""),
            "blocked_a": info.get("blocked_a"),
            "blocked_b": info.get("blocked_b"),
            "old_route": info.get("old_route", []),
            "new_route": list(robot.route),
            "recovery_time": recovery,
            "outcome": outcome,
        }
        self.replan_records.append(record)
        self._emit("replan", dict(record))

    def _close_recovery(self, robot: Robot, now: float) -> None:
        if robot.recovery_started is None:
            return
        recovery = now - robot.recovery_started
        info = robot.recovery_info
        robot.recovery_started, robot.recovery_info = None, {}
        if robot.task is not None:
            robot.task.recovery_time += recovery
        outcome = "rerouted" if info.get("rerouted") else "waited for reopening"
        self._record_replan(robot, now, info, recovery, outcome)
        self._log(
            "REPLAN",
            f"{robot.id} is moving again {recovery:.0f} s after the blockage on "
            f"{corridor_name(info.get('blocked_a'), info.get('blocked_b'))} ({outcome}).",
            now=now,
            robot=robot,
            task=robot.task,
        )

    def _apply_new_route(self, robot: Robot, plan: RoutePlan, now: float, why: str) -> None:
        old = " → ".join(robot.route) or "none"
        reason = self._route_reason(plan.nodes[0], plan.nodes[-1], plan)
        self._set_route(robot, plan, now, "replan", why + " " + reason)
        if robot.task is not None:
            robot.task.replans += 1
        if robot.recovery_started is not None:
            robot.recovery_info["rerouted"] = True
        self._log(
            "REPLAN",
            f"{robot.id} replanned from {plan.nodes[0]}: {plan.describe()} ({plan.distance:.0f} m). {why} {reason}",
            now=now,
            robot=robot,
            task=robot.task,
            detail=f"Previous route: {old}",
        )

    def _enter_waiting(self, robot: Robot, now: float, why: str) -> None:
        if robot.state != RobotState.WAITING:
            robot.resume_state = robot.state
        self._clear_corridor_wait(robot)
        robot.state = RobotState.WAITING
        self._log(
            "REPLAN",
            f"{robot.id} is holding position ({self.location_text(robot)}) because {why}. "
            "It will continue as soon as a route is available.",
            now=now,
            robot=robot,
            task=robot.task,
        )

    def _blocked_at_node(self, robot: Robot, nxt: str, now: float) -> None:
        edge = (robot.node, nxt)
        self._open_recovery(robot, now, "stopped at node", edge)
        self._log(
            "DISRUPTION",
            f"{robot.id} stopped at {robot.node}: corridor {corridor_name(*edge)} ahead is blocked.",
            now=now,
            robot=robot,
            task=robot.task,
        )
        if not self.config.replanning:
            self._enter_waiting(robot, now, "dynamic replanning is disabled and the planned corridor is closed")
            return
        plan = self.graph.plan_route(robot.node, robot.target, self.config.alpha)
        if plan is None:
            self._enter_waiting(robot, now, f"no alternative route to {robot.target} is open")
            return
        self._apply_new_route(robot, plan, now, f"Corridor {corridor_name(*edge)} is blocked.")
        self._start_hold(robot, self.config.replan_stop_time, "replan", now)

    def _blocked_on_edge(self, robot: Robot, now: float) -> None:
        u, v = robot.node, robot.edge_to
        length = self.graph.distance(u, v)
        self._open_recovery(robot, now, "stopped inside corridor", (u, v))
        self._log(
            "DISRUPTION",
            f"{robot.id} stopped inside corridor {corridor_name(u, v)} after {robot.edge_progress:.0f} m: "
            "the corridor was blocked ahead.",
            now=now,
            robot=robot,
            task=robot.task,
        )
        if not self.config.replanning:
            self._enter_waiting(robot, now, "dynamic replanning is disabled and the corridor is closed")
            return
        # Reverse to the node the robot came from. The blockage is ahead, so
        # the stretch already travelled is clear.
        robot.node, robot.edge_to = v, u
        robot.edge_progress = max(0.0, length - robot.edge_progress)
        robot.retreating = True
        plan = self.graph.plan_route(u, robot.target, self.config.alpha)
        if plan is None:
            robot.route = [u]
            self._log(
                "REPLAN",
                f"{robot.id} is reversing to {u}. No alternative route to {robot.target} is open yet.",
                now=now,
                robot=robot,
                task=robot.task,
            )
        else:
            self._apply_new_route(robot, plan, now, f"Reversing to {u} because {corridor_name(u, v)} is blocked.")
        self._start_hold(robot, self.config.replan_stop_time, "replan", now)

    def _try_resume(self, robot: Robot, now: float) -> bool:
        target = robot.target
        resume = robot.resume_state or RobotState.RETURNING
        if target is None:
            self._clear_corridor_wait(robot)
            robot.state = RobotState.IDLE
            return False

        if robot.waiting_for_corridor is not None:
            a, b = robot.waiting_for_corridor
            queue = self._corridor_wait_queues.get(self._corridor_key(a, b), [])
            still_next = (
                robot.edge_to is None
                and robot.node == a
                and len(robot.route) >= 2
                and robot.route[1] == b
            )
            if still_next and self.graph.has_corridor(a, b) and not self.graph.is_blocked(a, b):
                owner = self.reservation_owner(a, b)
                if (owner is not None and owner != robot.id) or (queue and queue[0] != robot.id):
                    return False
                # Keep the queue entry until _reserve_corridor succeeds. This
                # prevents a later robot in this same simulation step overtaking.
                robot.state = resume
                robot.seen_version = self.graph.version
                return True
            # Its route changed or the corridor closed while it waited. Remove
            # its ticket before attempting normal route recovery.
            self._clear_corridor_wait(robot)

        if robot.edge_to is not None:
            # Held inside a corridor (baseline behaviour): wait for it to reopen.
            if not self.graph.has_corridor(robot.node, robot.edge_to) or self.graph.is_blocked(robot.node, robot.edge_to):
                if self.config.replanning and self.graph.has_corridor(robot.node, robot.edge_to):
                    robot.state = resume  # replanning was switched on: let the edge logic reverse out
                    robot.seen_version = self.graph.version
                    return True
                return False
            robot.state = resume
            robot.seen_version = self.graph.version
            self._close_recovery(robot, now)
            return True

        if self.config.replanning:
            plan = self.graph.plan_route(robot.node, target, self.config.alpha)
            if plan is None:
                return False
            robot.state = resume
            if list(plan.nodes) != robot.route:
                self._apply_new_route(robot, plan, now, "A route has become available.")
            robot.seen_version = self.graph.version
            return True

        if len(robot.route) >= 2:
            nxt = robot.route[1]
            if self.graph.has_corridor(robot.node, nxt) and not self.graph.is_blocked(robot.node, nxt):
                robot.state = resume
                robot.seen_version = self.graph.version
                return True
            return False
        plan = self.graph.plan_route(robot.node, target, self.config.alpha)
        if plan is None:
            return False
        robot.state = resume
        self._set_route(robot, plan, now, "resume", "Route recomputed after waiting.")
        return True

    def _check_route_ahead(self, robot: Robot, now: float) -> None:
        """Called when the map changed while the robot is travelling."""
        cfg = self.config
        if robot.target is None or not (cfg.replanning or cfg.reoptimise):
            return
        route = robot.route
        blocked_edge = None
        for a, b in zip(route, route[1:]):
            if not self.graph.has_corridor(a, b) or self.graph.is_blocked(a, b):
                blocked_edge = (a, b)
                break

        if blocked_edge is not None:
            if not cfg.replanning:
                return
            if robot.edge_to is None and blocked_edge == (route[0], route[1]):
                return  # about to enter the closed corridor: stop first, then replan
            plan = self.graph.plan_route(robot.anchor, robot.target, cfg.alpha)
            if plan is None:
                return  # keep going; the robot will stop before the closed corridor
            info = {
                "kind": "rerouted while moving",
                "blocked_a": blocked_edge[0],
                "blocked_b": blocked_edge[1],
                "old_route": list(route),
                "detected_at": now,
            }
            self._apply_new_route(
                robot, plan, now,
                f"Corridor {corridor_name(*blocked_edge)} on the planned route was blocked; rerouting without stopping.",
            )
            self._record_replan(robot, now, info, 0.0, "rerouted")
            return

        if cfg.reoptimise and cfg.alpha > 0 and len(route) >= 2:
            plan = self.graph.plan_route(robot.anchor, robot.target, cfg.alpha)
            if plan is None or list(plan.nodes) == route:
                return
            current_cost = self.graph.route_cost(route, cfg.alpha)
            if plan.cost < current_cost * (1.0 - cfg.reoptimise_gain):
                self._set_route(robot, plan, now, "re-optimise", "Congestion changed.")
                self._log(
                    "ROUTE",
                    f"{robot.id} switched route because congestion changed: {plan.describe()} "
                    f"(weighted cost {plan.cost:.1f} instead of {current_cost:.1f}).",
                    now=now,
                    robot=robot,
                    task=robot.task,
                )

    # ----------------------------------------------------------------- metrics

    def metrics(self) -> dict:
        tasks = [t for t in self.tasks.values() if t.status != "cancelled"]
        done = [t for t in tasks if t.status == "completed"]
        started = [t for t in tasks if t.assigned_at is not None]

        def mean(values):
            values = list(values)
            return sum(values) / len(values) if values else None

        result = {
            "sim_time": self.clock,
            "tasks_total": len(tasks),
            "tasks_completed": len(done),
            "tasks_pending": len(self.pending_tasks()),
            "tasks_active": len(self.active_tasks()),
            "completion_rate": (len(done) / len(tasks)) if tasks else None,
            "avg_delivery_time": mean(t.delivery_time for t in done),
            "avg_waiting_time": mean(t.waiting_time(self.clock) for t in started),
            "total_distance": sum(r.total_distance for r in self.robots),
            "total_energy_consumed_wh": sum(r.energy_consumed_wh for r in self.robots),
            "total_energy_charged_wh": sum(r.energy_charged_wh for r in self.robots),
            "average_battery_percent": mean(r.battery_percent for r in self.robots),
            "charging_robots": sum(1 for r in self.robots if r.state == RobotState.CHARGING),
            "corridor_waits": sum(1 for event in self.events if event.category == "TRAFFIC"),
            "occupied_corridors": len(self._corridor_reservations),
            "avg_distance_per_delivery": mean(t.distance for t in done),
            "replans": sum(1 for r in self.replan_records if r["outcome"] == "rerouted"),
            "disruption_encounters": len(self.replan_records),
            "avg_recovery_time": mean(r["recovery_time"] for r in self.replan_records),
            "total_recovery_time": sum(r["recovery_time"] for r in self.replan_records),
            "disruptions": len(self.disruptions),
        }
        for level, label in PRIORITY_LABELS.items():
            key = label.lower()
            result[f"avg_delivery_time_{key}"] = mean(t.delivery_time for t in done if t.priority == level)
            result[f"avg_waiting_time_{key}"] = mean(t.waiting_time(self.clock) for t in started if t.priority == level)
        return result
