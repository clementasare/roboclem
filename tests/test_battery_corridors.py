from __future__ import annotations

import pytest

from backend.hospital_graph import HospitalGraph
from backend.live_map import hospital_snapshot
from backend.robot_simulator import RobotState, SimConfig, Simulation


def tiny_hospital() -> HospitalGraph:
    graph = HospitalGraph()
    graph.add_department("Reception", 0, 0)
    graph.add_department("Pharmacy", 10, 0)
    graph.add_corridor("Reception", "Pharmacy", 10)
    return graph


def test_first_order_energy_consumption_and_return_budget():
    sim = Simulation(
        tiny_hospital(),
        SimConfig(
            home="Reception", robot_speed=10, service_time=0.1,
            battery_capacity_wh=100, energy_per_metre_wh=1,
            battery_reserve_fraction=0.15, battery_low_fraction=0.30,
        ),
    )
    task = sim.submit_task("Reception", "Pharmacy", priority=2)
    sim.run_until(10, dt=0.1)

    robot = sim.robots[0]
    assert task.status == "completed"
    assert robot.node == "Reception"
    assert robot.energy_consumed_wh == pytest.approx(24)  # 20 m + two 2 Wh service operations
    # Returning to dock triggers a top-up, so the charge meter reflects the
    # energy replenished after the 24 Wh first-order mission draw.
    assert robot.battery_wh == pytest.approx(100)
    assert robot.energy_charged_wh == pytest.approx(24)
    assert sim.metrics()["total_energy_consumed_wh"] == pytest.approx(24)


def test_low_battery_robot_charges_at_dock_and_resumes_idle():
    sim = Simulation(
        tiny_hospital(),
        SimConfig(home="Reception", battery_capacity_wh=100, battery_low_fraction=0.30),
    )
    robot = sim.robots[0]
    robot.battery_wh = 20
    sim._start_charging(robot, now=0, reason="test low battery")
    assert robot.state == RobotState.CHARGING

    sim.step(10)
    assert robot.state == RobotState.IDLE
    assert robot.battery_wh == pytest.approx(100)
    assert robot.energy_charged_wh == pytest.approx(80)
    assert sim.metrics()["charging_robots"] == 0


def test_mission_is_deferred_when_full_battery_cannot_cover_reserve():
    sim = Simulation(
        tiny_hospital(),
        SimConfig(
            home="Reception", battery_capacity_wh=25,
            battery_reserve_fraction=0.15, battery_low_fraction=0.30,
        ),
    )
    task = sim.submit_task("Reception", "Pharmacy", priority=2)
    sim.step(0.1)

    assert task.status == "pending"
    assert sim.robots[0].task is None
    assert any(event.category == "BATTERY" and "deferred" in event.message for event in sim.events)


def test_opposite_direction_robots_wait_for_single_corridor_reservation():
    sim = Simulation(
        tiny_hospital(),
        SimConfig(home="Reception", return_to_dock=False, battery_capacity_wh=500),
        num_robots=3,
    )
    first, second, third = sim.robots
    first.state = RobotState.TO_DROPOFF
    first.target = "Pharmacy"
    first.route = ["Reception", "Pharmacy"]
    for robot in (second, third):
        robot.node = "Pharmacy"
        robot.state = RobotState.RETURNING
        robot.target = "Reception"
        robot.route = ["Pharmacy", "Reception"]

    sim.step(0.1)
    key = sim._corridor_key("Reception", "Pharmacy")
    assert sim.reservation_owner("Reception", "Pharmacy") == first.id
    assert second.state == RobotState.WAITING
    assert third.state == RobotState.WAITING
    assert second.edge_to is None  # both wait at the department rather than entering
    assert third.edge_to is None
    assert sim._corridor_wait_queues[key] == [second.id, third.id]

    snapshot = hospital_snapshot(sim)
    corridor = snapshot["corridors"][0]
    assert corridor["occupied_by"] == first.id
    assert snapshot["robots"][0]["battery_percent"] == pytest.approx(100)

    # FIFO order is preserved even though the robots travel in opposite directions.
    sim.run_until(9, dt=0.1)
    assert sim.reservation_owner("Reception", "Pharmacy") == second.id
    assert third.state == RobotState.WAITING
    sim.run_until(18, dt=0.1)
    assert sim.reservation_owner("Reception", "Pharmacy") == third.id
    sim.run_until(30, dt=0.1)
    assert sim.reservation_owner("Pharmacy", "Reception") is None
    assert second.node == "Reception"
    assert third.node == "Reception"
    assert second.state == RobotState.IDLE
    assert third.state == RobotState.IDLE


def test_cancelled_corridor_waiter_does_not_block_later_robots():
    sim = Simulation(
        tiny_hospital(),
        SimConfig(home="Reception", return_to_dock=False),
        num_robots=3,
    )
    first, cancelled, next_waiter = sim.robots
    first.state = RobotState.TO_DROPOFF
    first.target = "Pharmacy"
    first.route = ["Reception", "Pharmacy"]
    for robot in (cancelled, next_waiter):
        robot.node = "Pharmacy"
        robot.state = RobotState.RETURNING
        robot.target = "Reception"
        robot.route = ["Pharmacy", "Reception"]

    sim.step(0.1)
    key = sim._corridor_key("Reception", "Pharmacy")
    assert sim._corridor_wait_queues[key] == [cancelled.id, next_waiter.id]

    cancelled.target = None
    sim.step(0.1)
    assert cancelled.state == RobotState.IDLE
    assert sim._corridor_wait_queues[key] == [next_waiter.id]


def test_battery_config_rejects_inconsistent_thresholds():
    with pytest.raises(ValueError, match="thresholds"):
        SimConfig(battery_reserve_fraction=0.4, battery_low_fraction=0.3)
