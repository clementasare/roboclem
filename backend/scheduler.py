"""Delivery tasks and the two scheduling policies compared in the project.

Priority policy
    Each pending task gets the score  S = P + beta * W  where P is the
    priority level (High 3, Medium 2, Low 1), W is the time the task has been
    waiting in seconds and beta is the waiting weight. The highest score is
    served first. Because W keeps growing, a low priority task cannot be
    postponed forever: with beta = 0.01 it gains one priority level for every
    100 seconds in the queue.

FIFO policy (baseline)
    Tasks are served strictly in order of arrival and priority is ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

PRIORITY_LABELS: dict[int, str] = {3: "High", 2: "Medium", 1: "Low"}

_PRIORITY_WORDS: dict[str, int] = {
    "3": 3, "high": 3, "urgent": 3, "critical": 3, "emergency": 3, "stat": 3,
    "2": 2, "medium": 2, "normal": 2, "standard": 2, "moderate": 2,
    "1": 1, "low": 1, "routine": 1, "non-urgent": 1,
}

OPEN_STATUSES = ("pending", "assigned", "in_transit")


def parse_priority(value) -> Optional[int]:
    """Accept 1-3, numeric strings or words such as 'urgent'. None if invalid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if float(value).is_integer() and int(value) in PRIORITY_LABELS else None
    if isinstance(value, str):
        return _PRIORITY_WORDS.get(value.strip().lower())
    return None


@dataclass
class DeliveryTask:
    id: int
    pickup: str
    dropoff: str
    item: str
    priority: int
    created_at: float
    status: str = "pending"  # pending, assigned, in_transit, completed, cancelled
    source: str = "manual"  # gemini, offline or manual
    request_text: str = ""
    robot_id: Optional[str] = None
    assigned_at: Optional[float] = None
    picked_up_at: Optional[float] = None
    completed_at: Optional[float] = None
    distance: float = 0.0
    replans: int = 0
    recovery_time: float = 0.0
    route_taken: list[str] = field(default_factory=list)

    @property
    def priority_label(self) -> str:
        return PRIORITY_LABELS.get(self.priority, "?")

    def waiting_time(self, now: float) -> float:
        """Seconds between submission and assignment (or now, if still queued)."""
        end = self.assigned_at if self.assigned_at is not None else now
        return max(0.0, end - self.created_at)

    @property
    def delivery_time(self) -> Optional[float]:
        """Seconds from submission to hand-over."""
        if self.completed_at is None:
            return None
        return self.completed_at - self.created_at

    def as_record(self, now: float) -> dict:
        return {
            "task_id": self.id,
            "pickup": self.pickup,
            "dropoff": self.dropoff,
            "item": self.item,
            "priority": self.priority,
            "priority_label": self.priority_label,
            "status": self.status,
            "source": self.source,
            "request_text": self.request_text,
            "robot_id": self.robot_id,
            "created_at": self.created_at,
            "assigned_at": self.assigned_at,
            "picked_up_at": self.picked_up_at,
            "completed_at": self.completed_at,
            "waiting_time": self.waiting_time(now),
            "delivery_time": self.delivery_time,
            "distance": self.distance,
            "replans": self.replans,
            "recovery_time": self.recovery_time,
            "route_taken": list(self.route_taken),
        }


@dataclass
class ScoredTask:
    task: DeliveryTask
    score: float
    waiting: float


class Scheduler:
    POLICIES = ("priority", "fifo")

    def __init__(self, policy: str = "priority", beta: float = 0.01) -> None:
        if policy not in self.POLICIES:
            raise ValueError(f"Unknown scheduling policy '{policy}'.")
        if beta < 0:
            raise ValueError("The waiting weight beta cannot be negative.")
        self.policy = policy
        self.beta = float(beta)

    def score(self, task: DeliveryTask, now: float) -> float:
        """S = P + beta * W."""
        return task.priority + self.beta * task.waiting_time(now)

    def rank(self, tasks: Iterable[DeliveryTask], now: float) -> list[ScoredTask]:
        """Pending tasks ordered from first to last to be served."""
        scored = [ScoredTask(t, self.score(t, now), t.waiting_time(now)) for t in tasks]
        if self.policy == "fifo":
            scored.sort(key=lambda s: (s.task.created_at, s.task.id))
        else:
            # Ties go to the older request, then to the lower task number.
            scored.sort(key=lambda s: (-s.score, s.task.created_at, s.task.id))
        return scored

    def select(self, tasks: Iterable[DeliveryTask], now: float) -> Optional[ScoredTask]:
        ranked = self.rank(tasks, now)
        return ranked[0] if ranked else None

    def explain(self, chosen: ScoredTask, ranked: list[ScoredTask]) -> str:
        """Plain-language reason for a scheduling decision, for the activity log."""
        task = chosen.task
        others = [s for s in ranked if s.task.id != task.id]
        if self.policy == "fifo":
            text = (
                f"FIFO: task #{task.id} is the oldest waiting request "
                f"({chosen.waiting:.0f} s in queue). Priority is not considered."
            )
            skipped = [s for s in others if s.task.priority > task.priority]
            if skipped:
                ids = ", ".join(f"#{s.task.id}" for s in skipped[:4])
                text += f" Higher priority tasks still waiting: {ids}."
            return text

        text = (
            f"Task #{task.id} has the highest score: S = P + βW = "
            f"{task.priority} + {self.beta:g} × {chosen.waiting:.0f} s = {chosen.score:.2f} "
            f"({task.priority_label} priority)."
        )
        if others:
            runner = others[0]
            text += (
                f" Next in line is #{runner.task.id} with {runner.score:.2f} "
                f"({runner.task.priority_label}, waited {runner.waiting:.0f} s)."
            )
        overtaken = [s for s in others if s.task.priority > task.priority]
        if overtaken:
            text += (
                " The waiting-time term lifted this task above a higher priority "
                "request, which is the starvation safeguard at work."
            )
        return text
