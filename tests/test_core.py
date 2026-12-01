"""Verification checks for the backend modules.

Run from the project folder with:  python -m pytest -q
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import agent  # noqa: E402
from backend.database import Database  # noqa: E402
from backend.hospital_graph import HospitalGraph  # noqa: E402
from backend.robot_simulator import RobotState, SimConfig, Simulation  # noqa: E402
from backend.scheduler import DeliveryTask, Scheduler, parse_priority  # noqa: E402


def make_sim(**config):
    settings = dict(return_to_dock=False)
    settings.update(config)
    return Simulation(HospitalGraph.default(), SimConfig(**settings))


def run(sim, seconds, dt=0.25):
    for _ in range(int(seconds / dt)):
        sim.step(dt)


# ------------------------------------------------------------------ graph


def test_default_layout_meets_the_brief():
    graph = HospitalGraph.default()
    required = {"Reception", "Pharmacy", "Laboratory", "Emergency Department", "General Ward", "Medical Storage"}
    assert required <= set(graph.departments())
    assert len(graph.corridors()) >= 10


def test_shortest_route_uses_distance_only():
    graph = HospitalGraph.default()
    plan = graph.plan_route("Pharmacy", "Emergency Department", alpha=0.0)
    assert plan.nodes == ("Pharmacy", "Radiology", "Emergency Department")
    assert plan.distance == pytest.approx(87)


def test_congestion_cost_formula_and_detour():
    graph = HospitalGraph.default()
    # C(e) = D(e) * (1 + alpha * G(e))
    assert graph.edge_cost("Radiology", "Emergency Department", alpha=1.5) == pytest.approx(44 * (1 + 1.5 * 0.8))
    plan = graph.plan_route("Pharmacy", "Emergency Department", alpha=1.5)
    assert plan.nodes == ("Pharmacy", "Radiology", "Laboratory", "Emergency Department")
    assert plan.distance > 87  # longer in metres, cheaper once congestion is counted


def test_blocked_corridors_are_never_used():
    graph = HospitalGraph.default()
    graph.set_blocked("Pharmacy", "Radiology", True)
    plan = graph.plan_route("Pharmacy", "Emergency Department", alpha=0.0)
    assert ("Pharmacy", "Radiology") not in list(zip(plan.nodes, plan.nodes[1:]))
    assert graph.validate_route(plan.nodes)[0]
    assert not graph.validate_route(["Pharmacy", "Radiology"])[0]


def test_disconnected_target_returns_none():
    graph = HospitalGraph.default()
    for neighbour in list(graph.graph.neighbors("Reception")):
        graph.set_blocked("Reception", neighbour, True)
    assert graph.plan_route("Reception", "ICU") is None
    assert graph.plan_route("Nowhere", "ICU") is None


def test_name_resolution():
    graph = HospitalGraph.default()
    assert graph.resolve("the lab") == "Laboratory"
    assert graph.resolve("ER") == "Emergency Department"
    assert graph.resolve("icu") == "ICU"
    assert graph.resolve("Cafeteria") is None
    assert graph.resolve("") is None


def test_invalid_corridor_inputs_are_rejected():
    graph = HospitalGraph.default()
    with pytest.raises(ValueError):
        graph.add_corridor("Reception", "Reception", 10)
    with pytest.raises(ValueError):
        graph.add_corridor("Reception", "ICU", -5)
    with pytest.raises(ValueError):
        graph.add_corridor("Reception", "Pharmacy", 10)  # already exists


# -------------------------------------------------------------- scheduler


def _task(task_id, priority, created):
    return DeliveryTask(task_id, "Pharmacy", "ICU", "x", priority, created)


def test_priority_policy_prefers_urgent_tasks():
    tasks = [_task(1, 1, 0.0), _task(2, 3, 5.0), _task(3, 2, 2.0)]
    order = [s.task.id for s in Scheduler("priority", beta=0.01).rank(tasks, now=10.0)]
    assert order == [2, 3, 1]


def test_fifo_policy_ignores_priority():
    tasks = [_task(1, 1, 0.0), _task(2, 3, 5.0), _task(3, 2, 2.0)]
    order = [s.task.id for s in Scheduler("fifo").rank(tasks, now=10.0)]
    assert order == [1, 3, 2]


def test_score_formula_and_starvation_guard():
    scheduler = Scheduler("priority", beta=0.01)
    old_low = _task(1, 1, 0.0)
    new_high = _task(2, 3, 250.0)
    assert scheduler.score(old_low, now=250.0) == pytest.approx(1 + 0.01 * 250)
    # After 250 s the low priority task outranks a fresh high priority one.
    assert scheduler.select([old_low, new_high], now=250.0).task.id == 1
    # With beta = 0 waiting never helps.
    assert Scheduler("priority", beta=0.0).select([old_low, new_high], now=250.0).task.id == 2


def test_parse_priority():
    assert parse_priority("urgent") == 3
    assert parse_priority("Low") == 1
    assert parse_priority(2) == 2
    assert parse_priority("whenever") is None
    assert parse_priority(7) is None


# -------------------------------------------------------------- simulator


def test_robot_moves_progressively_without_teleporting():
    sim = make_sim()
    robot = sim.robots[0]
    sim.submit_task("Pharmacy", "ICU", 2)
    dt = 0.25
    last = sim.robot_position(robot)
    for _ in range(2000):
        sim.step(dt)
        x, y = sim.robot_position(robot)
        moved = ((x - last[0]) ** 2 + (y - last[1]) ** 2) ** 0.5
        # Map coordinates are drawn to roughly the same scale as corridor
        # lengths, so one step can never cover more than a couple of metres.
        assert moved <= sim.config.robot_speed * dt * 1.6 + 1e-6
        last = (x, y)
    assert sim.tasks[1].status == "completed"


def test_delivery_lifecycle_and_timestamps():
    sim = make_sim()
    task = sim.submit_task("Pharmacy", "ICU", "high", item="insulin")
    run(sim, 400)
    assert task.status == "completed"
    assert task.created_at <= task.assigned_at <= task.picked_up_at <= task.completed_at
    assert task.route_taken[0] == "Reception" and task.route_taken[-1] == "ICU"
    assert "Pharmacy" in task.route_taken
    assert task.distance == pytest.approx(41 + 34)
    assert sim.robots[0].state == RobotState.IDLE


def test_robot_returns_to_dock_when_enabled():
    sim = make_sim(return_to_dock=True)
    sim.submit_task("Reception", "Pharmacy", 2)
    run(sim, 400)
    robot = sim.robots[0]
    assert sim.tasks[1].status == "completed"
    assert robot.node == "Reception" and robot.state == RobotState.IDLE


def test_invalid_requests_are_rejected():
    sim = make_sim()
    with pytest.raises(ValueError):
        sim.submit_task("Pharmacy", "Cafeteria", 2)
    with pytest.raises(ValueError):
        sim.submit_task("Pharmacy", "Pharmacy", 2)
    with pytest.raises(ValueError):
        sim.submit_task("Pharmacy", "ICU", "sometime")
    assert not sim.tasks


def test_priority_scheduling_changes_service_order():
    def order(policy):
        sim = make_sim(policy=policy)
        sim.submit_task("Pharmacy", "ICU", 1)
        sim.submit_task("Laboratory", "General Ward", 1)
        sim.submit_task("Medical Storage", "Emergency Department", 3)
        run(sim, 1500)
        done = sorted(sim.completed_tasks(), key=lambda t: t.completed_at)
        return [t.id for t in done]

    assert order("fifo") == [1, 2, 3]
    assert order("priority")[0] == 3


def _never_on_blocked_corridor(sim, robot):
    if robot.edge_to is None or robot.retreating:
        return True
    if not sim.graph.is_blocked(robot.node, robot.edge_to):
        return True
    return robot.state == RobotState.WAITING  # held in place, not advancing


def test_block_while_inside_corridor_triggers_retreat_and_replan():
    sim = make_sim(alpha=0.0)
    robot = sim.robots[0]
    task = sim.submit_task("Reception", "Radiology", 3)
    while not (robot.edge_to == "Radiology" and robot.edge_progress > 10):
        sim.step(0.25)
    progress_at_block = robot.edge_progress
    sim.block_corridor("Reception", "Radiology")
    sim.step(0.25)
    assert robot.retreating
    assert robot.edge_progress == pytest.approx(66 - progress_at_block, abs=0.5)  # position preserved
    for _ in range(4000):
        sim.step(0.25)
        assert _never_on_blocked_corridor(sim, robot)
    assert task.status == "completed"
    assert task.replans >= 1
    assert ("Reception", "Radiology") not in list(zip(task.route_taken[1:], task.route_taken[2:]))
    assert sim.replan_records and sim.replan_records[0]["recovery_time"] > 0


def test_block_ahead_reroutes_before_reaching_it():
    sim = make_sim(alpha=0.0)
    robot = sim.robots[0]
    task = sim.submit_task("Reception", "Emergency Department", 3)
    while robot.state != RobotState.TO_DROPOFF or robot.edge_to != "Radiology":
        sim.step(0.25)
    sim.block_corridor("Radiology", "Emergency Department")
    for _ in range(4000):
        sim.step(0.25)
        assert _never_on_blocked_corridor(sim, robot)
    assert task.status == "completed"
    assert task.replans == 1
    assert task.route_taken[-2:] != ["Radiology", "Emergency Department"]


def test_no_route_waits_then_resumes_when_reopened():
    sim = make_sim()
    robot = sim.robots[0]
    task = sim.submit_task("Reception", "ICU", 3)
    run(sim, 3)  # robot is loading at Reception
    for neighbour in list(sim.graph.graph.neighbors("Reception")):
        sim.block_corridor("Reception", neighbour)
    run(sim, 60)
    assert robot.state == RobotState.WAITING
    assert robot.node == "Reception" and robot.edge_to is None
    assert task.status == "in_transit"
    sim.unblock_corridor("Reception", "Pharmacy")
    run(sim, 400)
    assert task.status == "completed"


def test_baseline_waits_for_corridor_instead_of_replanning():
    sim = Simulation(HospitalGraph.default(), SimConfig.baseline(return_to_dock=False))
    robot = sim.robots[0]
    task = sim.submit_task("Reception", "Radiology", 2)
    while not (robot.edge_to == "Radiology" and robot.edge_progress > 10):
        sim.step(0.25)
    sim.block_corridor("Reception", "Radiology")
    run(sim, 100)
    assert robot.state == RobotState.WAITING and robot.edge_to == "Radiology"
    held_at = robot.edge_progress
    run(sim, 50)
    assert robot.edge_progress == held_at
    sim.unblock_corridor("Reception", "Radiology")
    run(sim, 300)
    assert task.status == "completed" and task.replans == 0
    assert task.recovery_time >= 149


def test_two_robots_share_the_queue():
    sim = Simulation(HospitalGraph.default(), SimConfig(return_to_dock=False), num_robots=2)
    sim.submit_task("Pharmacy", "ICU", 2)
    sim.submit_task("Medical Storage", "Laboratory", 2)
    sim.step(0.25)
    assert {t.robot_id for t in sim.tasks.values()} == {"R1", "R2"}
    run(sim, 500)
    assert len(sim.completed_tasks()) == 2


@pytest.mark.parametrize("seed", range(40))
def test_randomised_runs_keep_safety_invariants(seed):
    """Random tasks, blockages and setting changes; the robot must stay safe and finish."""
    import random

    rng = random.Random(seed)
    graph = HospitalGraph.default()
    graph.randomise_congestion(rng)
    config = SimConfig(
        random_disruptions=True,
        disruption_rate=rng.choice([0.5, 2.0, 4.0]),
        congestion_drift=True,
        replanning=rng.random() < 0.7,
        policy=rng.choice(["priority", "fifo"]),
        alpha=rng.choice([0.0, 1.5, 3.0]),
        return_to_dock=rng.random() < 0.5,
        service_time=rng.choice([0.0, 8.0]),
        replan_stop_time=rng.choice([0.0, 3.0]),
    )
    sim = Simulation(graph, config, num_robots=rng.choice([1, 1, 2, 3]), seed=seed)
    departments = graph.departments()
    dt = rng.choice([0.25, 0.5, 1.0, 3.0])
    for _ in range(int(4500 / dt)):
        if sim.clock < 900 and rng.random() < 0.007 * dt:
            sim.submit_task(*rng.sample(departments, 2), rng.choice([1, 2, 3]))
        if sim.clock < 1500 and rng.random() < 0.004 * dt:  # operator may close any corridor
            corridor = rng.choice(graph.corridors())
            sim.block_corridor(corridor["a"], corridor["b"], duration=rng.uniform(20, 200))
        if rng.random() < 0.002 * dt:
            sim.config.replanning = not sim.config.replanning
        if sim.clock > 1500:
            sim.config.random_disruptions = False
        before = [(r.node, r.edge_to, r.edge_progress) for r in sim.robots]
        sim.step(dt)
        for robot, (node, edge_to, progress) in zip(sim.robots, before):
            if robot.edge_to is None:
                continue
            assert graph.has_corridor(robot.node, robot.edge_to)
            assert 0 <= robot.edge_progress <= graph.distance(robot.node, robot.edge_to) + 1e-6
            still_same_corridor = (robot.node, robot.edge_to) == (node, edge_to)
            if graph.is_blocked(robot.node, robot.edge_to) and not robot.retreating and still_same_corridor:
                assert robot.edge_progress <= progress + 1e-6  # no forward motion in a closed corridor
    # Once the disruptions have cleared, every delivery must have been completed.
    assert not graph.blocked_corridors()
    assert all(t.status == "completed" for t in sim.tasks.values())
    for task in sim.tasks.values():
        assert task.pickup in task.route_taken and task.route_taken[-1] == task.dropoff
        for a, b in zip(task.route_taken, task.route_taken[1:]):
            assert graph.has_corridor(a, b)  # the recorded path only uses real corridors


def test_experiment_runs_are_reproducible():
    from backend.experiments import run_single

    first = run_single("disruption", "proposed", seed=3)
    second = run_single("disruption", "proposed", seed=3)
    assert first == second


# ------------------------------------------------------------------ agent


@pytest.mark.parametrize(
    "text, pickup, dropoff, priority",
    [
        ("Take urgent medicine from Pharmacy to ICU", "Pharmacy", "ICU", 3),
        ("Deliver blood samples to the lab from the ER", "Emergency Department", "Laboratory", 2),
        ("Routine: bring dressings from storage to the ward", "Medical Storage", "General Ward", 1),
        ("ICU needs IV fluids from medical storage immediately", "Medical Storage", "ICU", 3),
        ("pharmacy -> reception, no rush", "Pharmacy", "Reception", 1),
        ("Send lab results from Laboratory to Emergency Department", "Laboratory", "Emergency Department", 2),
    ],
)
def test_offline_interpreter(text, pickup, dropoff, priority):
    result = agent.interpret_offline(text, HospitalGraph.default())
    assert not result.errors, result.errors
    assert len(result.actions) == 1
    params = result.actions[0].params
    assert (params["pickup"], params["dropoff"], params["priority"]) == (pickup, dropoff, priority)


def test_offline_interpreter_rejects_unknown_places_and_vague_text():
    graph = HospitalGraph.default()
    assert agent.interpret_offline("Take coffee from the cafeteria to the helipad", graph).errors
    assert agent.interpret_offline("Bring something to ICU", graph).errors
    assert agent.interpret_offline("", graph).errors


def test_offline_interpreter_handles_corridor_commands():
    graph = HospitalGraph.default()
    result = agent.interpret_offline("Block the corridor between Pharmacy and ICU", graph)
    assert result.actions[0].params == {"a": "Pharmacy", "b": "ICU", "blocked": True}
    result = agent.interpret_offline("Reopen the corridor between pharmacy and icu", graph)
    assert result.actions[0].params["blocked"] is False
    assert agent.interpret_offline("Block the corridor between Reception and ICU", graph).errors


def test_validation_guards_tool_arguments():
    graph = HospitalGraph.default()
    params, errors = agent.validate_delivery(graph, "pharmacy", "icu", "HIGH", "insulin <script>")
    assert not errors and params["priority"] == 3 and "<" not in params["item"]
    assert agent.validate_delivery(graph, "Pharmacy", "Mars", "high")[1]
    assert agent.validate_delivery(graph, "Pharmacy", "ICU", "eventually")[1]
    assert agent.validate_delivery(graph, None, 42, "high")[1]


def test_interpret_falls_back_when_gemini_fails(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("429 rate limit for key SECRET-KEY")

    monkeypatch.setattr(agent, "interpret_with_gemini", boom)
    result = agent.interpret("Take urgent medicine from Pharmacy to ICU", HospitalGraph.default(), api_key="SECRET-KEY")
    assert result.source == "offline" and len(result.actions) == 1
    assert "SECRET-KEY" not in result.fallback_reason


def test_gemini_tools_validate_and_record_actions():
    graph = HospitalGraph.default()
    result = agent.Interpretation(source="gemini")
    create, set_status, list_departments = agent.build_tools(graph, result)
    assert create("Pharmacy", "ICU", "high", "insulin")["status"] == "queued"
    assert create("Pharmacy", "Helipad", "high")["status"] == "rejected"
    assert set_status("Pharmacy", "ICU", True)["status"] == "accepted"
    assert "ICU" in list_departments()["departments"]
    assert [a.kind for a in result.actions] == ["delivery", "corridor"]
    assert result.errors


# --------------------------------------------------------------- database


def test_database_records_a_full_delivery(tmp_path):
    db = Database(tmp_path / "test.db")
    session = db.start_session("test")
    sim = Simulation(HospitalGraph.default(), SimConfig(alpha=0.0, return_to_dock=False), recorder=db.recorder(session))
    sim.submit_task("Reception", "Radiology", 3)
    run(sim, 20)
    sim.block_corridor("Reception", "Radiology")
    run(sim, 600)
    deliveries = db.fetch("deliveries", session)
    assert deliveries[0]["status"] == "completed" and deliveries[0]["replans"] >= 1
    assert db.fetch("activity_log", session)
    assert db.fetch("robot_movements", session)
    assert db.fetch("routes", session)
    assert db.fetch("disruptions", session)
    assert db.fetch("replans", session)
    with pytest.raises(ValueError):
        db.fetch("users; DROP TABLE deliveries")
    db.close()
