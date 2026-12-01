"""Plotly figures for the dashboard. No Streamlit imports here, so the figures
can be built and checked without a running app."""

from __future__ import annotations

import plotly.graph_objects as go

from .experiments import CONFIGURATIONS, METRICS, SCENARIOS
from .robot_simulator import RobotState, Simulation

BG = "#0b0f19"
SURFACE = "#131c31"
BORDER = "#24324f"
TEXT = "#f8fafc"
MUTED = "#94a3b8"
CYAN = "#38bdf8"
GREEN = "#10b981"
AMBER = "#f59e0b"
RED = "#ef4444"
SLATE = "#64748b"

PRIORITY_COLORS = {"High": RED, "Medium": AMBER, "Low": CYAN}
ROBOT_COLORS = [CYAN, "#a78bfa", "#f472b6", "#facc15"]
TRANSPARENT = "rgba(0,0,0,0)"


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def _mix(a: str, b: str, t: float) -> str:
    ra, ga, ba = _hex_to_rgb(a)
    rb, gb, bb = _hex_to_rgb(b)
    t = max(0.0, min(1.0, t))
    return f"rgb({ra + (rb - ra) * t:.0f},{ga + (gb - ga) * t:.0f},{ba + (bb - ba) * t:.0f})"


def congestion_color(level: float) -> str:
    """Quiet corridors are muted blue, busy ones shade through amber to orange."""
    if level <= 0.5:
        return _mix("#3b5683", AMBER, level / 0.5)
    return _mix(AMBER, "#f97316", (level - 0.5) / 0.5)


def style(fig: go.Figure, height: int = 320, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=TRANSPARENT,
        height=height,
        margin=dict(l=10, r=10, t=44 if title else 12, b=10),
        font=dict(color=TEXT, size=12),
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0, xanchor="left") if title else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(color=TEXT)),
    )
    fig.update_xaxes(gridcolor="#1c2740", zerolinecolor="#1c2740", linecolor=BORDER, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#1c2740", zerolinecolor="#1c2740", linecolor=BORDER, tickfont=dict(color=MUTED))
    return fig


def empty_figure(message: str, height: int = 320, title: str | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color=MUTED, size=13), x=0.5, y=0.5, xref="paper", yref="paper")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, height, title)


# ------------------------------------------------------------------ the map


def hospital_map(sim: Simulation, height: int = 520) -> go.Figure:
    graph = sim.graph
    alpha = sim.config.alpha
    fig = go.Figure()

    # Corridors: one trace each so every corridor can carry its own colour.
    for corridor in graph.corridors():
        a, b = corridor["a"], corridor["b"]
        (x0, y0), (x1, y1) = graph.position(a), graph.position(b)
        blocked = corridor["blocked"]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(
                    color=RED if blocked else congestion_color(corridor["congestion"]),
                    width=4,
                    dash="dot" if blocked else "solid",
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        status = "BLOCKED" if blocked else "Open"
        hover = (
            f"<b>{a} – {b}</b><br>Distance {corridor['distance']:.0f} m<br>"
            f"Congestion {corridor['congestion']:.0%}<br>"
            f"Route cost {graph.edge_cost(a, b, alpha):.1f} (α = {alpha:g})<br>Status: {status}"
        )
        label = "✕ BLOCKED" if blocked else f"{corridor['distance']:.0f} m · {corridor['congestion']:.0%}"
        fig.add_annotation(
            x=(x0 + x1) / 2,
            y=(y0 + y1) / 2,
            text=label,
            showarrow=False,
            font=dict(size=10, color="#fecaca" if blocked else "#cbd5e1"),
            bgcolor="#7f1d1d" if blocked else BG,
            bordercolor=RED if blocked else BORDER,
            borderwidth=1,
            borderpad=2,
            hovertext=hover,
            hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(color=TEXT)),
        )

    # Remaining route of each robot, drawn from its current position.
    for index, robot in enumerate(sim.robots):
        if robot.state == RobotState.IDLE or not robot.route:
            continue
        color = ROBOT_COLORS[index % len(ROBOT_COLORS)]
        points = [sim.robot_position(robot)] + [graph.position(n) for n in robot.route if graph.has_department(n)]
        if len(points) < 2:
            continue
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=13), opacity=0.18, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=4), hoverinfo="skip", showlegend=False))

    # Departments.
    pickups = {r.task.pickup for r in sim.robots if r.task and r.task.status == "assigned"}
    dropoffs = {r.task.dropoff for r in sim.robots if r.task}
    waiting_at: dict[str, int] = {}
    for task in sim.pending_tasks():
        waiting_at[task.pickup] = waiting_at.get(task.pickup, 0) + 1
    names = graph.departments()
    xs, ys, borders, widths, positions, hovers, labels = [], [], [], [], [], [], []
    for name in names:
        x, y = graph.position(name)
        xs.append(x)
        ys.append(y)
        role = "Department"
        border, width = "#5b6b8a", 2
        if name in dropoffs:
            border, width, role = GREEN, 4, "Current destination"
        if name in pickups:
            border, width, role = AMBER, 4, "Current pickup"
        borders.append(border)
        widths.append(width)
        positions.append("top center" if y > 0 else "bottom center")
        queued = waiting_at.get(name, 0)
        label = name + (" (dock)" if name == sim.config.home else "")
        labels.append(label)
        hovers.append(f"<b>{name}</b><br>{role}<br>Requests waiting for pickup: {queued}")
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=30, color=SURFACE, line=dict(color=borders, width=widths)),
            text=labels,
            textposition=positions,
            textfont=dict(color=TEXT, size=12),
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # Robots.
    for index, robot in enumerate(sim.robots):
        x, y = sim.robot_position(robot)
        color = ROBOT_COLORS[index % len(ROBOT_COLORS)]
        stopped = robot.state == RobotState.WAITING or robot.hold_reason == "replan"
        task = f"Task #{robot.task.id}: {robot.task.item}" if robot.task else "No task"
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(size=17, color=AMBER if stopped else color, line=dict(color="#ffffff", width=2.5)),
                text=[f"<b>{robot.id}</b>"],
                textposition="middle right",
                textfont=dict(color="#ffffff", size=12),
                hovertext=f"<b>{robot.id}</b><br>{robot.status_text}<br>{sim.location_text(robot)}<br>{task}",
                hoverinfo="text",
                showlegend=False,
            )
        )

    all_x = [graph.position(n)[0] for n in names] or [0]
    all_y = [graph.position(n)[1] for n in names] or [0]
    style(fig, height)
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        uirevision="hospital-map",
        dragmode="pan",
    )
    fig.update_xaxes(visible=False, range=[min(all_x) - 20, max(all_x) + 24])
    fig.update_yaxes(visible=False, range=[min(all_y) - 16, max(all_y) + 16], scaleanchor="x", scaleratio=1)
    return fig


# ---------------------------------------------------------------- analytics


def delivery_time_chart(records: list[dict]) -> go.Figure:
    title = "Delivery time per completed task (s)"
    done = [r for r in records if r["status"] == "completed"]
    if not done:
        return empty_figure("No completed deliveries yet.", title=title)
    fig = go.Figure()
    for label, color in PRIORITY_COLORS.items():
        rows = [r for r in done if r["priority_label"] == label]
        if not rows:
            continue
        fig.add_trace(
            go.Bar(
                x=[f"#{r['task_id']}" for r in rows],
                y=[r["delivery_time"] for r in rows],
                name=label,
                marker_color=color,
                customdata=[[r["waiting_time"], r["pickup"], r["dropoff"]] for r in rows],
                hovertemplate="Task %{x}<br>%{customdata[1]} to %{customdata[2]}<br>"
                "Delivery time %{y:.0f} s<br>of which waiting %{customdata[0]:.0f} s<extra></extra>",
            )
        )
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=[f"#{r['task_id']}" for r in sorted(done, key=lambda r: r["task_id"])])
    return style(fig, title=title)


def distance_chart(records: list[dict]) -> go.Figure:
    title = "Distance travelled per completed task (m)"
    done = sorted((r for r in records if r["status"] == "completed"), key=lambda r: r["task_id"])
    if not done:
        return empty_figure("No completed deliveries yet.", title=title)
    fig = go.Figure(
        go.Bar(
            x=[f"#{r['task_id']}" for r in done],
            y=[r["distance"] for r in done],
            marker_color=[AMBER if r["replans"] else CYAN for r in done],
            customdata=[[r["replans"], " → ".join(r["route_taken"])] for r in done],
            hovertemplate="Task %{x}<br>%{y:.0f} m, %{customdata[0]} replan(s)<br>%{customdata[1]}<extra></extra>",
        )
    )
    fig.update_xaxes(type="category")
    fig.add_annotation(
        text="Amber bars were replanned at least once", showarrow=False, xref="paper", yref="paper",
        x=1, y=1.12, xanchor="right", font=dict(size=11, color=MUTED),
    )
    return style(fig, title=title)


def status_chart(records: list[dict]) -> go.Figure:
    title = "Task status"
    if not records:
        return empty_figure("No delivery requests yet.", title=title)
    order = [("completed", "Completed", GREEN), ("in_transit", "In transit", CYAN), ("assigned", "Assigned", "#818cf8"),
             ("pending", "Pending", AMBER), ("cancelled", "Cancelled", SLATE)]
    labels, values, colors = [], [], []
    for key, label, color in order:
        count = sum(1 for r in records if r["status"] == key)
        if count:
            labels.append(label)
            values.append(count)
            colors.append(color)
    completed = sum(1 for r in records if r["status"] == "completed")
    counted = sum(1 for r in records if r["status"] != "cancelled")
    fig = go.Figure(
        go.Pie(labels=labels, values=values, hole=0.62, marker=dict(colors=colors, line=dict(color=BG, width=2)),
               textinfo="label+value", textfont=dict(color=TEXT), sort=False)
    )
    rate = f"{completed / counted:.0%}" if counted else "n/a"
    fig.add_annotation(text=f"<b>{rate}</b><br>completed", showarrow=False, font=dict(size=16, color=TEXT))
    fig.update_layout(showlegend=False)
    return style(fig, title=title)


def recovery_chart(replans: list[dict]) -> go.Figure:
    title = "Recovery time per blockage encountered (s)"
    if not replans:
        return empty_figure("No blockage has affected a robot yet.", title=title)
    fig = go.Figure(
        go.Bar(
            x=[f"{i + 1}" for i in range(len(replans))],
            y=[r["recovery_time"] for r in replans],
            marker_color=[CYAN if r["outcome"] == "rerouted" else AMBER for r in replans],
            customdata=[[f"{r['blocked_a']} – {r['blocked_b']}", r["kind"], r["outcome"], r["robot_id"]] for r in replans],
            hovertemplate="%{customdata[3]} at %{customdata[0]}<br>%{customdata[1]}, %{customdata[2]}<br>"
            "Recovery %{y:.1f} s<extra></extra>",
        )
    )
    fig.update_xaxes(type="category", title=dict(text="Encounter", font=dict(color=MUTED, size=11)))
    return style(fig, title=title)


def waiting_chart(records: list[dict]) -> go.Figure:
    title = "Average waiting time by priority (s)"
    started = [r for r in records if r["assigned_at"] is not None]
    if not started:
        return empty_figure("No task has been assigned yet.", title=title)
    labels, values, colors, counts = [], [], [], []
    for label, color in PRIORITY_COLORS.items():
        rows = [r["waiting_time"] for r in started if r["priority_label"] == label]
        if rows:
            labels.append(label)
            values.append(sum(rows) / len(rows))
            colors.append(color)
            counts.append(len(rows))
    fig = go.Figure(
        go.Bar(x=labels, y=values, marker_color=colors, text=[f"{v:.0f} s" for v in values], textposition="outside",
               customdata=counts, hovertemplate="%{x}: %{y:.0f} s over %{customdata} task(s)<extra></extra>", cliponaxis=False)
    )
    return style(fig, title=title)


def experiment_chart(rows: list[dict], metric: str) -> go.Figure:
    label, unit, _ = METRICS[metric]
    title = f"{label}{f' ({unit})' if unit else ''}"
    fig = go.Figure()
    scale = 100.0 if metric == "completion_rate" else 1.0
    for key, color in (("baseline", SLATE), ("proposed", CYAN)):
        values = []
        for scenario in SCENARIOS:
            row = next((r for r in rows if r["scenario"] == scenario and r["configuration"] == key), None)
            value = row.get(metric) if row else None
            values.append(None if value is None else value * scale)
        fig.add_trace(
            go.Bar(
                x=list(SCENARIOS.values()),
                y=values,
                name=CONFIGURATIONS[key].split(" (")[0],
                marker_color=color,
                text=["" if v is None else (f"{v:.1f}" if v < 100 else f"{v:.0f}") for v in values],
                textposition="outside",
                cliponaxis=False,
            )
        )
    fig.update_layout(barmode="group", bargap=0.3)
    return style(fig, height=340, title=title)
