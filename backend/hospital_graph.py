"""Hospital floor model.

Departments are graph nodes and corridors are weighted, undirected edges.
Every corridor carries three attributes:

    distance    length in metres, D(e)
    congestion  live congestion level between 0 and 1, G(e)
    blocked     True when the corridor is closed to traffic

Route planning uses Dijkstra's algorithm from NetworkX with the edge cost

    C(e) = D(e) * (1 + alpha * G(e))

Blocked corridors are never offered to the planner. With alpha = 0 the cost
reduces to plain distance, which is the baseline used in the evaluation.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Iterable, Optional

import networkx as nx

# Fictional single-floor layout. Coordinates are metres on a floor plan and
# are only used for drawing; corridor lengths are stored on the edges.
DEFAULT_DEPARTMENTS: dict[str, tuple[float, float]] = {
    "Reception": (0.0, 0.0),
    "Pharmacy": (32.0, 26.0),
    "Medical Storage": (32.0, -26.0),
    "Radiology": (66.0, 0.0),
    "ICU": (66.0, 30.0),
    "Laboratory": (66.0, -30.0),
    "General Ward": (102.0, 26.0),
    "Emergency Department": (102.0, -26.0),
}

# (department a, department b, distance in metres, congestion 0..1)
DEFAULT_CORRIDORS: list[tuple[str, str, float, float]] = [
    ("Reception", "Pharmacy", 41, 0.20),
    ("Reception", "Medical Storage", 41, 0.10),
    ("Reception", "Radiology", 66, 0.60),
    ("Pharmacy", "ICU", 34, 0.30),
    ("Pharmacy", "Radiology", 43, 0.20),
    ("Medical Storage", "Laboratory", 34, 0.20),
    ("Medical Storage", "Radiology", 43, 0.30),
    ("ICU", "Radiology", 30, 0.50),
    ("Laboratory", "Radiology", 30, 0.20),
    ("ICU", "General Ward", 36, 0.20),
    ("Laboratory", "Emergency Department", 36, 0.10),
    ("Radiology", "General Ward", 44, 0.50),
    ("Radiology", "Emergency Department", 44, 0.80),
    ("General Ward", "Emergency Department", 52, 0.20),
]

DEFAULT_HOME = "Reception"

# Spoken or abbreviated names people use for the default departments.
ALIASES: dict[str, str] = {
    "front desk": "Reception",
    "lobby": "Reception",
    "main entrance": "Reception",
    "dispensary": "Pharmacy",
    "lab": "Laboratory",
    "labs": "Laboratory",
    "pathology": "Laboratory",
    "emergency": "Emergency Department",
    "emergency room": "Emergency Department",
    "emergency dept": "Emergency Department",
    "er": "Emergency Department",
    "ed": "Emergency Department",
    "a&e": "Emergency Department",
    "casualty": "Emergency Department",
    "ward": "General Ward",
    "wards": "General Ward",
    "inpatient ward": "General Ward",
    "storage": "Medical Storage",
    "medical store": "Medical Storage",
    "store room": "Medical Storage",
    "storeroom": "Medical Storage",
    "supply room": "Medical Storage",
    "intensive care": "ICU",
    "intensive care unit": "ICU",
    "critical care unit": "ICU",
    "imaging": "Radiology",
    "x-ray": "Radiology",
    "xray": "Radiology",
}

# Aliases that are also ordinary words. In free text they only count as a
# department when a preposition comes first ("to emergency").
AMBIGUOUS_IN_TEXT = {"emergency"}

_PREPOSITION_BEFORE = re.compile(r"\b(?:to|from|at|in|into)\s+(?:the\s+)?$")


@dataclass(frozen=True)
class RoutePlan:
    """A validated path between two departments."""

    nodes: tuple[str, ...]
    distance: float
    cost: float

    @property
    def hops(self) -> int:
        return max(0, len(self.nodes) - 1)

    def describe(self) -> str:
        return " → ".join(self.nodes)


def _normalise(name: str) -> str:
    text = re.sub(r"\s+", " ", str(name).strip().lower())
    text = text.strip(" .,;:!?\"'")
    if text.startswith("the "):
        text = text[4:]
    return text


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class HospitalGraph:
    """Configurable hospital layout with congestion-aware routing."""

    def __init__(self) -> None:
        self.graph = nx.Graph()
        # Incremented on every change so robots know when to re-check routes.
        self.version = 0

    # ------------------------------------------------------------------ build

    @classmethod
    def default(cls) -> "HospitalGraph":
        hospital = cls()
        for name, (x, y) in DEFAULT_DEPARTMENTS.items():
            hospital.add_department(name, x, y)
        for a, b, distance, congestion in DEFAULT_CORRIDORS:
            hospital.add_corridor(a, b, distance, congestion)
        return hospital

    def copy(self) -> "HospitalGraph":
        clone = HospitalGraph()
        clone.graph = self.graph.copy()
        clone.version = self.version
        return clone

    def _touch(self) -> None:
        self.version += 1

    # ------------------------------------------------------------ departments

    def departments(self) -> list[str]:
        return list(self.graph.nodes)

    def has_department(self, name: str) -> bool:
        return name in self.graph

    def position(self, name: str) -> tuple[float, float]:
        return self.graph.nodes[name]["pos"]

    def add_department(self, name: str, x: float, y: float) -> str:
        name = re.sub(r"\s+", " ", str(name).strip())
        if not name:
            raise ValueError("A department needs a name.")
        if len(name) > 40:
            raise ValueError("Department names are limited to 40 characters.")
        if any(_normalise(name) == _normalise(existing) for existing in self.graph):
            raise ValueError(f"A department called '{name}' already exists.")
        self.graph.add_node(name, pos=(float(x), float(y)))
        self._touch()
        return name

    def remove_department(self, name: str) -> None:
        if name not in self.graph:
            raise ValueError(f"Unknown department '{name}'.")
        self.graph.remove_node(name)
        self._touch()

    # -------------------------------------------------------------- corridors

    def has_corridor(self, a: str, b: str) -> bool:
        return self.graph.has_edge(a, b)

    def add_corridor(
        self, a: str, b: str, distance: float, congestion: float = 0.0, blocked: bool = False
    ) -> None:
        if a not in self.graph or b not in self.graph:
            raise ValueError("Both ends of a corridor must be existing departments.")
        if a == b:
            raise ValueError("A corridor must connect two different departments.")
        if self.graph.has_edge(a, b):
            raise ValueError(f"A corridor between {a} and {b} already exists.")
        if not distance or float(distance) <= 0:
            raise ValueError("Corridor distance must be greater than zero.")
        self.graph.add_edge(
            a,
            b,
            distance=float(distance),
            congestion=clamp(float(congestion), 0.0, 1.0),
            blocked=bool(blocked),
        )
        self._touch()

    def remove_corridor(self, a: str, b: str) -> None:
        if not self.graph.has_edge(a, b):
            raise ValueError(f"There is no corridor between {a} and {b}.")
        self.graph.remove_edge(a, b)
        self._touch()

    def corridors(self) -> list[dict]:
        return [
            {
                "a": a,
                "b": b,
                "distance": data["distance"],
                "congestion": data["congestion"],
                "blocked": data["blocked"],
            }
            for a, b, data in self.graph.edges(data=True)
        ]

    def distance(self, a: str, b: str) -> float:
        return self.graph[a][b]["distance"]

    def congestion(self, a: str, b: str) -> float:
        return self.graph[a][b]["congestion"]

    def is_blocked(self, a: str, b: str) -> bool:
        return bool(self.graph[a][b]["blocked"])

    def blocked_corridors(self) -> list[tuple[str, str]]:
        return [(a, b) for a, b, data in self.graph.edges(data=True) if data["blocked"]]

    def set_blocked(self, a: str, b: str, blocked: bool) -> bool:
        """Open or close a corridor. Returns True when the state changed."""
        if not self.graph.has_edge(a, b):
            raise ValueError(f"There is no corridor between {a} and {b}.")
        if self.graph[a][b]["blocked"] == bool(blocked):
            return False
        self.graph[a][b]["blocked"] = bool(blocked)
        self._touch()
        return True

    def set_congestion(self, a: str, b: str, congestion: float) -> None:
        if not self.graph.has_edge(a, b):
            raise ValueError(f"There is no corridor between {a} and {b}.")
        value = clamp(float(congestion), 0.0, 1.0)
        if abs(self.graph[a][b]["congestion"] - value) > 1e-9:
            self.graph[a][b]["congestion"] = value
            self._touch()

    def set_distance(self, a: str, b: str, distance: float) -> None:
        if not self.graph.has_edge(a, b):
            raise ValueError(f"There is no corridor between {a} and {b}.")
        if float(distance) <= 0:
            raise ValueError("Corridor distance must be greater than zero.")
        if abs(self.graph[a][b]["distance"] - float(distance)) > 1e-9:
            self.graph[a][b]["distance"] = float(distance)
            self._touch()

    def randomise_congestion(self, rng, low: float = 0.0, high: float = 0.9) -> None:
        for _, _, data in self.graph.edges(data=True):
            data["congestion"] = round(rng.uniform(low, high), 2)
        self._touch()

    def drift_congestion(self, rng, sigma: float = 0.05) -> None:
        """Random walk on every corridor, used to imitate changing foot traffic."""
        for _, _, data in self.graph.edges(data=True):
            data["congestion"] = clamp(data["congestion"] + rng.gauss(0.0, sigma), 0.0, 0.95)
        self._touch()

    def keeps_network_connected(self, a: str, b: str) -> bool:
        """True if every department stays reachable with corridor a-b closed."""
        open_edges = [
            (u, v)
            for u, v, data in self.graph.edges(data=True)
            if not data["blocked"] and {u, v} != {a, b}
        ]
        view = nx.Graph()
        view.add_nodes_from(self.graph.nodes)
        view.add_edges_from(open_edges)
        return view.number_of_nodes() > 0 and nx.is_connected(view)

    # ---------------------------------------------------------------- routing

    def edge_cost(self, a: str, b: str, alpha: float = 0.0) -> float:
        """C(e) = D(e) * (1 + alpha * G(e))."""
        data = self.graph[a][b]
        return data["distance"] * (1.0 + alpha * data["congestion"])

    def plan_route(self, source: str, target: str, alpha: float = 0.0) -> Optional[RoutePlan]:
        """Cheapest open route, or None when the target cannot be reached."""
        if source not in self.graph or target not in self.graph:
            return None
        if source == target:
            return RoutePlan((source,), 0.0, 0.0)

        def weight(_u, _v, data):
            if data["blocked"]:
                return None  # NetworkX skips edges whose weight is None
            return data["distance"] * (1.0 + alpha * data["congestion"])

        try:
            nodes = nx.dijkstra_path(self.graph, source, target, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        return RoutePlan(tuple(nodes), self.route_distance(nodes), self.route_cost(nodes, alpha))

    def route_distance(self, nodes: Iterable[str]) -> float:
        nodes = list(nodes)
        return sum(self.graph[a][b]["distance"] for a, b in zip(nodes, nodes[1:]))

    def route_cost(self, nodes: Iterable[str], alpha: float = 0.0) -> float:
        nodes = list(nodes)
        return sum(self.edge_cost(a, b, alpha) for a, b in zip(nodes, nodes[1:]))

    def validate_route(self, nodes: Iterable[str]) -> tuple[bool, str]:
        """Check that a route only uses existing, open corridors."""
        nodes = list(nodes)
        if not nodes:
            return False, "The route is empty."
        for node in nodes:
            if node not in self.graph:
                return False, f"Unknown department '{node}'."
        for a, b in zip(nodes, nodes[1:]):
            if not self.graph.has_edge(a, b):
                return False, f"No corridor connects {a} and {b}."
            if self.graph[a][b]["blocked"]:
                return False, f"Corridor {a} – {b} is blocked."
        return True, "ok"

    # ------------------------------------------------------------ name lookup

    def _phrases(self) -> dict[str, str]:
        phrases: dict[str, str] = {}
        for node in self.graph.nodes:
            phrases[_normalise(node)] = node
        for alias, canonical in ALIASES.items():
            if canonical in self.graph:
                phrases.setdefault(alias, canonical)
        return phrases

    def resolve(self, name: str) -> Optional[str]:
        """Map free text such as 'the lab' or 'ER' to a department name."""
        if not isinstance(name, str) or not name.strip():
            return None
        key = _normalise(name)
        phrases = self._phrases()
        if key in phrases:
            return phrases[key]
        trimmed = re.sub(r"\b(department|dept|unit|room)\b\.?", "", key).strip()
        if trimmed and trimmed in phrases:
            return phrases[trimmed]
        close = difflib.get_close_matches(key, list(phrases), n=1, cutoff=0.84)
        return phrases[close[0]] if close else None

    def find_departments(self, text: str) -> list[tuple[int, int, str]]:
        """Locate department mentions in a sentence.

        Returns (start, end, department) tuples in reading order. Longer names
        win over shorter ones so "emergency department" is not read as "ed".
        """
        lowered = text.lower()
        taken: list[tuple[int, int, str]] = []
        phrases = self._phrases()
        for phrase in sorted(phrases, key=len, reverse=True):
            pattern = r"(?<![\w&])" + re.escape(phrase) + r"(?![\w&])"
            for match in re.finditer(pattern, lowered):
                start, end = match.span()
                if any(start < e and end > s for s, e, _ in taken):
                    continue
                if phrase in AMBIGUOUS_IN_TEXT and not _PREPOSITION_BEFORE.search(lowered[:start]):
                    continue
                taken.append((start, end, phrases[phrase]))
        return sorted(taken)
