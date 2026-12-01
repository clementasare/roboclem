"""Constant-speed movement and SQLite contention regression checks."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import math
import sqlite3
import time
from pathlib import Path

import pytest

from backend.database import Database
from backend.hospital_graph import HospitalGraph
from backend.live_map import hospital_snapshot
from backend.robot_simulator import RobotState, SimConfig, Simulation


@pytest.mark.parametrize("congestion", [0.0, 1.0])
def test_constant_physical_speed_on_every_corridor(congestion):
    graph = HospitalGraph.default()
    for edge in graph.corridors():
        a, b, distance = edge["a"], edge["b"], edge["distance"]
        graph.set_congestion(a, b, congestion)
        sim = Simulation(graph.copy(), SimConfig(home=a, return_to_dock=False))
        robot = sim.robots[0]
        robot.state = RobotState.RETURNING
        robot.target = b
        robot.route = [a, b]
        robot.seen_version = sim.graph.version
        last_progress = 0.0
        for _ in range(math.ceil(distance / (sim.config.robot_speed * .25)) + 1):
            sim.step(.25)
            if robot.edge_to is None:
                assert robot.node == b
                break
            expected_step = min(.25 * sim.config.robot_speed, distance - last_progress)
            assert robot.edge_progress - last_progress == pytest.approx(expected_step, abs=1e-7)
            last_progress = robot.edge_progress
        else:
            pytest.fail(f"Robot did not reach {b} from {a}")
        assert sim.clock == pytest.approx(distance / sim.config.robot_speed, abs=.25)


def test_visual_snapshot_uses_same_speed_across_short_and_long_edges():
    graph = HospitalGraph.default()
    snapshots = []
    for a, b in [("Radiology", "ICU"), ("Reception", "Radiology")]:
        graph.set_congestion(a, b, 1.0)
        sim = Simulation(graph.copy(), SimConfig(home=a))
        robot = sim.robots[0]
        robot.node, robot.edge_to = a, b
        robot.edge_progress = graph.distance(a, b) / 4
        robot.state = RobotState.RETURNING
        robot.target = b
        robot.route = [b]
        snapshots.append(hospital_snapshot(sim, playback_speed=12)["robots"][0])
    short, long = snapshots
    assert short["speed"] == long["speed"] == pytest.approx(14.4)
    assert long["segment"]["duration"] / short["segment"]["duration"] == pytest.approx(66 / 30, rel=.01)
    assert short["segment"]["duration"] == pytest.approx(30 * .75 / 14.4, abs=.001)


def _event(robot_id, index):
    return {
        "sim_time": float(index), "wall_time": datetime.now().isoformat(),
        "category": "SYSTEM", "robot_id": robot_id, "task_id": None,
        "message": f"event {robot_id}-{index}", "detail": "",
    }


def test_concurrent_threads_are_serialized_and_persisted(tmp_path):
    path = tmp_path / "concurrent.db"
    database = Database(path)
    session_id = database.start_session("threads")
    assert database._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"

    def write_events(worker):
        for index in range(50):
            database.record(session_id, "event", _event(f"R{worker}", index))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write_events, range(8)))
    assert database.flush()
    assert database.pending_writes == 0
    assert len(database.fetch("activity_log", session_id, limit=500)) == 400
    database.close()
    reopened = Database(path)
    assert len(reopened.fetch("activity_log", session_id, limit=500)) == 400
    reopened.close()


def test_external_sqlite_writer_does_not_stop_deliveries(tmp_path):
    path = tmp_path / "contended.db"
    database = Database(path)
    session_id = database.start_session("contended")
    external = sqlite3.connect(path)
    external.execute("BEGIN IMMEDIATE")
    external.execute("INSERT INTO sessions (started_at, label) VALUES ('now', 'external')")
    sim = Simulation(HospitalGraph.default(), SimConfig(return_to_dock=False), recorder=database.recorder(session_id))
    sim.submit_task("Reception", "Pharmacy", 3)
    start = time.monotonic()
    sim.run_until(120, dt=.25)
    assert time.monotonic() - start < 3.0
    assert sim.tasks[1].status == "completed"
    assert database.pending_writes > 0
    assert "busy" in database.storage_warning.lower()
    assert not database.clear_all()  # Never silently delete data under a lock.
    assert not database.close()  # Keep unsaved changes in memory while locked.
    external.commit()
    external.close()
    assert database.flush()
    assert database.pending_writes == 0
    assert database.fetch("deliveries", session_id)[0]["status"] == "completed"
    assert database.fetch("robot_movements", session_id)
    database.close()


def test_locked_session_is_queued_and_recovers(tmp_path):
    path = tmp_path / "sessions.db"
    database = Database(path)
    external = sqlite3.connect(path)
    external.execute("BEGIN IMMEDIATE")
    external.execute("INSERT INTO sessions (started_at, label) VALUES ('now', 'external')")
    session_id = database.start_session("temporary")
    assert session_id < 0
    database.record(session_id, "event", _event("R1", 1))
    assert database.pending_writes >= 2
    external.commit()
    external.close()
    assert database.flush()
    assert database.fetch("activity_log", session_id)[0]["message"] == "event R1-1"
    assert any(row["id"] == session_id for row in database.fetch("sessions"))
    database.close()


def test_unavailable_database_falls_back_without_blank_screen(tmp_path):
    path = tmp_path / "missing" / "Roboclem.db"
    database = Database(path)
    assert database.degraded
    assert "in-memory" in database.storage_warning
    session_id = database.start_session("offline")
    database.record(session_id, "event", _event("R1", 1))
    assert database.fetch("activity_log", session_id)[0]["message"] == "event R1-1"
    assert database.close()


def test_streamlit_starts_while_another_process_locks_sqlite(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    path = tmp_path / "startup_locked.db"
    Database(path).close()
    with sqlite3.connect(path) as external:
        external.execute("BEGIN IMMEDIATE")
        external.execute("INSERT INTO sessions (started_at, label) VALUES ('now', 'external')")
        monkeypatch.setenv("ROBOCLEM_DB_PATH", str(path))
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
        assert not app.exception
        assert len(app.metric) == 7
        session_id = app.session_state.session_id
        assert session_id < 0
        external.commit()

    app.run()
    assert not app.exception
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT id FROM sessions WHERE id=?", (session_id,)).fetchone()