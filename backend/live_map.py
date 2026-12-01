"""Live map snapshot and the browser-animated Streamlit map component.

The Python simulation owns all planning and safety decisions. The component
only receives read-only snapshots. Its JavaScript interpolates the latest
position at display refresh rate, so visible motion does not depend on how
quickly an entire Streamlit script can redraw a Plotly figure.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import math

from .robot_simulator import RobotState, Simulation

_ASSET_DIR = Path(__file__).resolve().parent / "frontend" / "smooth_map"


@lru_cache(maxsize=1)
def _component():
    from streamlit.components.v1 import declare_component

    return declare_component("roboclem_smooth_map_v3", path=str(_ASSET_DIR))


def _xy(graph, node: str) -> list[float]:
    x, y = graph.position(node)
    return [round(float(x), 3), round(float(y), 3)]


def _progress(sim: Simulation, robot) -> int:
    task = robot.task
    if task is None:
        return 0
    if robot.state in (RobotState.LOADING, RobotState.UNLOADING):
        return 100
    done = max(0.0, float(robot.leg_done))
    remaining = max(0.0, float(sim.remaining_distance(robot)))
    if robot.state == RobotState.WAITING:
        return 0
    total = done + remaining
    if math.isnan(total) or total <= 1e-9:
        return 0
    return max(0, min(100, int(round(done / total * 100))))


def hospital_snapshot(sim: Simulation, playback_speed: float = 12.0, running: bool = True) -> dict:
    """A compact, JSON-safe view of the simulation for the smooth map."""
    graph = sim.graph
    pickups = {
        robot.task.pickup
        for robot in sim.robots
        if robot.task is not None and robot.task.status == "assigned"
    }
    dropoffs = {robot.task.dropoff for robot in sim.robots if robot.task is not None}
    waiting: dict[str, int] = {}
    for task in sim.pending_tasks():
        waiting[task.pickup] = waiting.get(task.pickup, 0) + 1

    departments = []
    for name in graph.departments():
        departments.append(
            {
                "name": name,
                "x": _xy(graph, name)[0],
                "y": _xy(graph, name)[1],
                "pickup": name in pickups,
                "dropoff": name in dropoffs,
                "waiting": waiting.get(name, 0),
                "home": name == sim.config.home,
            }
        )

    corridors = []
    for corridor in graph.corridors():
        a, b = corridor["a"], corridor["b"]
        (x0, y0), (x1, y1) = graph.position(a), graph.position(b)
        corridors.append(
            {
                "a": a,
                "b": b,
                "x0": round(x0, 3),
                "y0": round(y0, 3),
                "x1": round(x1, 3),
                "y1": round(y1, 3),
                "distance": round(float(corridor["distance"]), 1),
                "congestion": round(float(corridor["congestion"]), 3),
                "blocked": bool(corridor["blocked"]),
                "occupied_by": sim.reservation_owner(a, b),
            }
        )

    robots = []
    for robot in sim.robots:
        task = robot.task
        x, y = sim.robot_position(robot)
        moving = robot.state in (RobotState.TO_PICKUP, RobotState.TO_DROPOFF, RobotState.RETURNING) and robot.hold_remaining <= 1e-9 and robot.edge_to is not None
        route = [_xy(graph, node) for node in robot.route]
        if not route or route[0] != [round(x, 2), round(y, 2)]:
            route.insert(0, [round(float(x), 2), round(float(y), 2)])
        stopped = robot.state == RobotState.WAITING or (
            robot.hold_reason == "replan" and robot.hold_remaining > 0
        )
        # Give the renderer an explicit segment. It must not infer whether the
        # robot has left a node: edge_to is set while travelling and equals the
        # next node; node is the last node stood on. This removes ambiguity.
        edge_end = robot.edge_to
        edge_start = robot.node
        on_edge = bool(edge_end and graph.has_corridor(edge_start, edge_end))
        segment = {
            "start": _xy(graph, edge_start),
            "end": _xy(graph, edge_end) if on_edge else [round(float(x), 2), round(float(y), 2)],
            "length": round(graph.distance(edge_start, edge_end), 2) if on_edge else 0.0,
            "progress": round(float(robot.edge_progress), 3) if on_edge else 0.0,
            "duration": round(
                (float(graph.distance(edge_start, edge_end)) - float(robot.edge_progress))
                / max(.1, float(sim.config.robot_speed) * float(playback_speed)),
                4,
            ) if on_edge else 0.0,
            "corridor": f"{edge_start} – {edge_end}" if on_edge else "",
        }
        robots.append(
            {
                "id": robot.id,
                "x": round(float(x), 3),
                "y": round(float(y), 3),
                "route": route,
                "state": robot.state.value,
                "status": robot.status_text,
                "stopped": bool(stopped),
                "retreating": bool(robot.retreating),
                "moving": bool(moving and running),
                "speed": round(float(sim.config.robot_speed) * float(playback_speed), 3),
                "segment": segment,
                "progress": _progress(sim, robot),
                "task": f"#{task.id} · {task.item}" if task else "No active delivery",
                "task_id": int(task.id) if task else None,
                "legs": f"{task.pickup} → {task.dropoff}" if task else "Standby",
                "target": robot.target or "–",
                "position_text": sim.location_text(robot),
                "distance": round(robot.total_distance, 1),
                "deliveries": robot.deliveries_completed,
                "battery_wh": round(float(robot.battery_wh), 1),
                "battery_percent": round(float(robot.battery_percent), 1),
                "energy_consumed_wh": round(float(robot.energy_consumed_wh), 1),
                "energy_charged_wh": round(float(robot.energy_charged_wh), 1),
            }
        )

    return {
        "clock": round(float(sim.clock), 2),
        "home": sim.config.home,
        "departments": departments,
        "corridors": corridors,
        "robots": robots,
        "pending": len(sim.pending_tasks()),
        "active": len(sim.active_tasks()),
        "completed": len(sim.completed_tasks()),
        "blocked": len(graph.blocked_corridors()),
        "signature": graph.version,
        "sequence": round(float(sim.clock), 3),
        "running": bool(running),
    }


def smooth_hospital_map(
    sim: Simulation, height: int = 520, playback_speed: float = 12.0,
    running: bool = True, run_id: int | str | None = None,
) -> None:
    """Render the live map without rerendering a Plotly figure every frame."""
    _component()(
        data={**hospital_snapshot(sim, playback_speed=playback_speed, running=running),
              "run_id": str(run_id) if run_id is not None else str(id(sim))},
        height=height,
        key="smooth_hospital_map",
        default=None,
    )
