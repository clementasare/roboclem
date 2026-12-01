"""Reproducible comparison of the baseline and proposed configurations.

Baseline   FIFO scheduling, shortest-distance routing (alpha = 0), no replanning.
Proposed   Priority scheduling (S = P + beta * W), congestion-sensitive routing
           (alpha = 1.5), dynamic replanning. Movement speed stays constant.

Three scenarios are generated from a random seed:

normal       Eight requests arriving over about eight minutes. Corridor
             congestion is randomised and drifts over time. No blockages.
disruption   The same kind of workload, with corridors closing at random
             (about one closure per simulated minute, each lasting 45-150 s).
competing    Ten requests submitted within twenty seconds, mixed priorities.

For a given seed both configurations face exactly the same requests, the same
congestion history and the same blockages. The environment uses its own random
generator, which does not depend on what the robot does.

Run from the project folder:

    python -m backend.experiments --seeds 10
"""

from __future__ import annotations

import argparse
import random
from statistics import mean
from typing import Callable, Optional

from .hospital_graph import HospitalGraph
from .robot_simulator import SimConfig, Simulation

SCENARIOS: dict[str, str] = {
    "normal": "Normal operation",
    "disruption": "Corridor disruption",
    "competing": "Competing delivery requests",
}
CONFIGURATIONS: dict[str, str] = {
    "baseline": "Baseline (FIFO + shortest distance)",
    "proposed": "Proposed (priority + congestion + replanning)",
}

HORIZON = 1800.0  # seconds of simulated time allowed per run
TIME_STEP = 0.5

ITEMS = ["medication", "blood samples", "IV fluids", "dressings", "lab results", "syringes", "oxygen masks"]

# metric key -> (label, unit, True when lower is better)
METRICS: dict[str, tuple[str, str, bool]] = {
    "completion_rate": ("Completion rate", "%", False),
    "avg_delivery_time": ("Avg delivery time", "s", True),
    "avg_delivery_time_high": ("Avg delivery time, High priority", "s", True),
    "avg_waiting_time": ("Avg waiting time", "s", True),
    "avg_waiting_time_high": ("Avg waiting time, High priority", "s", True),
    "avg_waiting_time_low": ("Avg waiting time, Low priority", "s", True),
    "total_distance": ("Total distance", "m", True),
    "total_energy_consumed_wh": ("Total energy consumed", "Wh", True),
    "avg_recovery_time": ("Avg recovery time", "s", True),
    "disruption_encounters": ("Blockages encountered", "", True),
}


def build_workload(scenario: str, seed: int, graph: HospitalGraph) -> list[dict]:
    """Seeded list of delivery requests with their arrival times."""
    rng = random.Random(f"{scenario}-workload-{seed}")
    departments = graph.departments()
    count = 10 if scenario == "competing" else 8
    requests = []
    clock = 0.0
    for _ in range(count):
        if scenario == "competing":
            arrival = rng.uniform(0.0, 20.0)
        else:
            clock += rng.expovariate(1.0 / 60.0)
            arrival = clock
        pickup, dropoff = rng.sample(departments, 2)
        priority = rng.choices([3, 2, 1], weights=[0.3, 0.4, 0.3])[0]
        requests.append(
            {
                "at": round(arrival, 1),
                "pickup": pickup,
                "dropoff": dropoff,
                "priority": priority,
                "item": rng.choice(ITEMS),
                "source": "experiment",
            }
        )
    return sorted(requests, key=lambda r: r["at"])


def environment_settings(scenario: str) -> dict:
    return {
        "congestion_drift": True,
        "random_disruptions": scenario == "disruption",
        "disruption_rate": 1.0,
        "return_to_dock": True,
    }


def run_single(scenario: str, configuration: str, seed: int) -> dict:
    """Run one scenario with one configuration and return its metrics."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'.")
    graph = HospitalGraph.default()
    graph.randomise_congestion(random.Random(f"congestion-{seed}"))
    env = environment_settings(scenario)
    config = SimConfig.baseline(**env) if configuration == "baseline" else SimConfig.proposed(**env)
    sim = Simulation(graph, config, num_robots=1, seed=seed)
    for request in build_workload(scenario, seed, graph):
        at = request.pop("at")
        sim.schedule(at, "submit", request)
    sim.run_until(HORIZON, dt=TIME_STEP, stop_when_quiet=True)
    result = sim.metrics()
    result["finished_at"] = sim.clock
    return result


def _average(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def run_evaluation(seeds: int = 10, progress: Optional[Callable[[float], None]] = None) -> list[dict]:
    """Run every scenario with both configurations and average over the seeds."""
    seeds = max(1, int(seeds))
    rows: list[dict] = []
    total = len(SCENARIOS) * len(CONFIGURATIONS) * seeds
    done = 0
    for scenario in SCENARIOS:
        for configuration in CONFIGURATIONS:
            runs = []
            for seed in range(1, seeds + 1):
                runs.append(run_single(scenario, configuration, seed))
                done += 1
                if progress is not None:
                    progress(done / total)
            row = {"scenario": scenario, "configuration": configuration, "seeds": seeds}
            for key in METRICS:
                row[key] = _average(r.get(key) for r in runs)
            rows.append(row)
    return rows


def format_value(key: str, value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    if key == "completion_rate":
        return f"{value * 100:.1f}"
    if key == "disruption_encounters":
        return f"{value:.1f}"
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.1f}"


def as_markdown(rows: list[dict]) -> str:
    lines = []
    for scenario, title in SCENARIOS.items():
        base = next(r for r in rows if r["scenario"] == scenario and r["configuration"] == "baseline")
        prop = next(r for r in rows if r["scenario"] == scenario and r["configuration"] == "proposed")
        lines.append(f"### {title}\n")
        lines.append("| Metric | Baseline | Proposed |")
        lines.append("| --- | ---: | ---: |")
        for key, (label, unit, _) in METRICS.items():
            if base[key] is None and prop[key] is None:
                continue
            suffix = f" ({unit})" if unit else ""
            lines.append(f"| {label}{suffix} | {format_value(key, base[key])} | {format_value(key, prop[key])} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ROBOCLEM baseline vs proposed evaluation.")
    parser.add_argument("--seeds", type=int, default=10, help="number of random seeds per scenario")
    args = parser.parse_args()
    rows = run_evaluation(args.seeds)
    print(f"Averages over {args.seeds} seeds, horizon {HORIZON:.0f} s, one robot.\n")
    print(as_markdown(rows))


if __name__ == "__main__":
    main()
