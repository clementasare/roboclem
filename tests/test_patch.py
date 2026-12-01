from __future__ import annotations

import os
import unittest
from pathlib import Path

from backend.hospital_graph import HospitalGraph
from backend.robot_simulator import SimConfig, Simulation

ROOT = Path(__file__).resolve().parents[1]


class CongestionTest(unittest.TestCase):
    def test_confirmed_gemini_model_is_the_default(self):
        from backend.agent import DEFAULT_MODEL

        self.assertEqual(DEFAULT_MODEL, "gemini-3.5-flash-lite")

    def test_each_request_has_one_to_four_congested_open_corridors(self):
        sim = Simulation(HospitalGraph.default(), SimConfig.proposed(), seed=123)
        requests = [
            ("Pharmacy", "ICU"),
            ("Medical Storage", "Emergency Department"),
            ("Radiology", "General Ward"),
            ("ICU", "Laboratory"),
        ]
        snapshots = []
        for pickup, dropoff in requests:
            sim.submit_task(pickup, dropoff, priority=2)
            open_levels = [c["congestion"] for c in sim.graph.corridors() if not c["blocked"]]
            busy = [value for value in open_levels if value >= 0.60]
            self.assertGreaterEqual(len(busy), 1)
            self.assertLessEqual(len(busy), min(4, len(open_levels)))
            self.assertTrue(all(value < 0.60 for value in open_levels if value < 0.60))
            snapshots.append(tuple(round(value, 4) for value in open_levels))
        self.assertGreater(len(set(snapshots)), 1, "Traffic should not stay fixed between requests")

    def test_three_free_robots_take_three_simultaneous_requests(self):
        sim = Simulation(HospitalGraph.default(), SimConfig.proposed(), num_robots=3, seed=44)
        pairs = [
            ("Pharmacy", "ICU"),
            ("Medical Storage", "Emergency Department"),
            ("Laboratory", "General Ward"),
        ]
        tasks = [sim.submit_task(a, b, priority=2) for a, b in pairs]
        sim.step(0.01)  # dispatches the waiting queue to every free robot
        self.assertEqual({task.robot_id for task in tasks}, {"R1", "R2", "R3"})


class DashboardSmokeTest(unittest.TestCase):
    def test_multiple_requests_and_buttons_do_not_raise(self):
        # Use an in-memory SQLite database: AppTest's cached Database connection
        # can outlive the test, and Windows will prevent TemporaryDirectory from
        # deleting a file while that cached connection is still open.
        from streamlit.testing.v1 import AppTest
        import streamlit as st

        previous_path = os.environ.get("ROBOCLEM_DB_PATH")
        try:
            st.cache_resource.clear()
            os.environ["ROBOCLEM_DB_PATH"] = ":memory:"
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            self.assertFalse(list(at.exception))
            submit = "FormSubmitter:nl_form-Submit request"
            for text in (
                "Take urgent medicine from Pharmacy to ICU",
                "Bring dressings from Medical Storage to Emergency Department",
            ):
                at.text_area(key="nl_text").set_value(text)
                at.button(key=submit).click().run()
                self.assertFalse(list(at.exception))
            for label in ("Step 10 s", "Proposed", "Trigger random disruption"):
                next(button for button in at.button if button.label == label).click().run()
                self.assertFalse(list(at.exception), label)
            at.button(key="FormSubmitter:congestion_form-Set congestion").click().run()
            self.assertFalse(list(at.exception), "Set congestion")
            next(button for button in at.button if button.label == "Reset").click().run()
            self.assertFalse(list(at.exception), "Reset")
            at.number_input(key="num_robots").set_value(3)
            next(button for button in at.button if button.label == "Reset").click().run()
            self.assertFalse(list(at.exception), "fleet reset")
            self.assertEqual(len(at.session_state["sim"].robots), 3)
        finally:
            st.cache_resource.clear()
            if previous_path is None:
                os.environ.pop("ROBOCLEM_DB_PATH", None)
            else:
                os.environ["ROBOCLEM_DB_PATH"] = previous_path


if __name__ == "__main__":
    unittest.main()
