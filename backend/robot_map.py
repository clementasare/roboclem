"""Persistent, browser-animated SVG map for the Streamlit dashboard.

The Python simulation remains authoritative. This component receives position
snapshots from Python and interpolates between them in the browser with
requestAnimationFrame, so Streamlit does not have to rebuild a Plotly figure
for every visible movement frame.
"""

from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

from .robot_simulator import MOVING_STATES, Simulation

_COMPONENT_PATH = Path(__file__).with_name("robot_map_component")
_robot_map_component = components.declare_component(
    "roboclem_robot_map",
    path=str(_COMPONENT_PATH),
)

ROBOT_COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#facc15"]


def build_map_data(sim: Simulation, speed_factor: float = 20.0, frame_ms: int = 100) -> dict:
    """Create a JSON-safe snapshot for the long-lived SVG component."""
    departments = [
        {
            "name": name,
            "x": float(sim.graph.position(name)[0]),
            "y": float(sim.graph.position(name)[1]),
            "home": name == sim.config.home,
        }
        for name in sim.graph.departments()
    ]
    corridors = [
        {
            **corridor,
            "distance": float(corridor["distance"]),
            "congestion": float(corridor["congestion"]),
            "blocked": bool(corridor["blocked"]),
            "cost": float(sim.graph.edge_cost(corridor["a"], corridor["b"], sim.config.alpha)),
            "id": f"{corridor['a']}|{corridor['b']}",
        }
        for corridor in sim.graph.corridors()
    ]

    robots = []
    for index, robot in enumerate(sim.robots):
        x, y = sim.robot_position(robot)
        edge_length = 0.0
        if robot.edge_to is not None and sim.graph.has_corridor(robot.node, robot.edge_to):
            edge_length = float(sim.graph.distance(robot.node, robot.edge_to))

        moving = (
            robot.state in MOVING_STATES
            and robot.edge_to is not None
            and robot.hold_remaining <= 0
            and not (robot.state.value == "Waiting for an open route")
        )
        task = robot.task
        robots.append(
            {
                "id": robot.id,
                "color": ROBOT_COLORS[index % len(ROBOT_COLORS)],
                "state": robot.state.value,
                "status": robot.status_text,
                "x": float(x),
                "y": float(y),
                "node": robot.node,
                "edge_to": robot.edge_to,
                "edge_progress": float(robot.edge_progress),
                "edge_length": edge_length,
                "edge_speed": float(sim.config.robot_speed),
                "motion_segments": list(robot.motion_segments),
                "moving": moving,
                "retreating": bool(robot.retreating),
                "route": list(robot.route),
                "target": robot.target,
                "pickup": task.pickup if task else None,
                "dropoff": task.dropoff if task else None,
                "task_id": task.id if task else None,
                "item": task.item if task else None,
                "priority": task.priority_label if task else None,
                "distance": float(robot.total_distance),
                "deliveries": int(robot.deliveries_completed),
            }
        )
        robot.motion_segments.clear()

    return {
        "departments": departments,
        "corridors": corridors,
        "robots": robots,
        "clock": float(sim.clock),
        "speed_factor": max(1.0, float(speed_factor)),
        "frame_ms": max(50, min(250, int(frame_ms))),
        "alpha": float(sim.config.alpha),
    }


def robot_map(sim: Simulation, speed_factor: float = 20.0, frame_ms: int = 100, height: int = 520, key: str = "robot-map"):
    """Render a persistent custom component. Its iframe is not recreated per frame."""
    return _robot_map_component(
        data=build_map_data(sim, speed_factor=speed_factor, frame_ms=frame_ms),
        height=int(height),
        key=key,
        default=None,
    )