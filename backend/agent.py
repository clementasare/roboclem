"""Natural-language request interpreter.

Two interpreters produce the same output type:

Gemini (online)
    Uses the google-genai SDK with native Python function calling. Plain
    Python functions are passed as tools; the SDK builds their schemas from
    the type hints and docstrings, the model chooses which tool to call and
    with what arguments, and the SDK runs the function and returns its result
    to the model. The tools do not touch the simulation. They validate the
    arguments and record a proposed action, which the dashboard then applies.

Offline (fallback)
    A deterministic parser built on regular expressions and the department
    name table. It is used when no API key is configured, when the SDK is not
    installed, or when the Gemini call fails for any reason, so the
    application stays usable without a network connection.

Whatever the source, every proposed action goes through the same validation
functions before it reaches the simulator.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional

from .hospital_graph import HospitalGraph
from .scheduler import PRIORITY_LABELS, parse_priority

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_REQUEST_CHARS = 500
DEFAULT_ITEM = "medical supplies"


@dataclass
class AgentAction:
    kind: str  # "delivery" or "corridor"
    params: dict


@dataclass
class Interpretation:
    source: str  # "gemini" or "offline"
    actions: list[AgentAction] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # how the request was read
    reply: str = ""  # free-text answer from the model, if any
    fallback_reason: Optional[str] = None


# ------------------------------------------------------------------ API key


def key_from_environment() -> Optional[str]:
    """Read the Gemini key from the environment or a local .env file."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def _redact(text: str, secret: Optional[str]) -> str:
    if secret:
        text = text.replace(secret, "[key hidden]")
    return text


# --------------------------------------------------------------- validation


def validate_delivery(graph: HospitalGraph, pickup, dropoff, priority="medium", item=DEFAULT_ITEM):
    """Return (params, errors). params is None when anything is wrong."""
    errors: list[str] = []
    known = ", ".join(graph.departments())
    start = graph.resolve(pickup) if isinstance(pickup, str) else None
    end = graph.resolve(dropoff) if isinstance(dropoff, str) else None
    if start is None:
        errors.append(f"Pickup location '{pickup}' is not a known department. Known departments: {known}.")
    if end is None:
        errors.append(f"Destination '{dropoff}' is not a known department. Known departments: {known}.")
    if start is not None and start == end:
        errors.append("Pickup and destination are the same department.")
    level = parse_priority(priority)
    if level is None:
        errors.append(f"Priority '{priority}' is not valid. Use high, medium or low.")
    clean_item = re.sub(r"[^\w\s\-/,.()%+']", "", str(item or "")).strip()
    clean_item = " ".join(clean_item.split())[:80] or DEFAULT_ITEM
    if errors:
        return None, errors
    return {"pickup": start, "dropoff": end, "priority": level, "item": clean_item}, []


def validate_corridor(graph: HospitalGraph, department_a, department_b, blocked):
    errors: list[str] = []
    a = graph.resolve(department_a) if isinstance(department_a, str) else None
    b = graph.resolve(department_b) if isinstance(department_b, str) else None
    if a is None:
        errors.append(f"'{department_a}' is not a known department.")
    if b is None:
        errors.append(f"'{department_b}' is not a known department.")
    if a and b and not graph.has_corridor(a, b):
        errors.append(f"There is no corridor directly connecting {a} and {b}.")
    if not isinstance(blocked, bool):
        errors.append("The corridor status must be true (blocked) or false (open).")
    if errors:
        return None, errors
    return {"a": a, "b": b, "blocked": blocked}, []


# ------------------------------------------------------------ Gemini (tools)


def build_tools(graph: HospitalGraph, result: Interpretation) -> list:
    """Create the Python functions that Gemini is allowed to call."""

    def create_delivery_request(pickup: str, dropoff: str, priority: str, item: str = DEFAULT_ITEM) -> dict:
        """Queue one delivery for the hospital robot.

        Args:
            pickup: Department where the robot collects the item.
            dropoff: Department where the robot delivers the item.
            priority: One of "high", "medium" or "low".
            item: Short description of what is being carried.
        """
        params, errors = validate_delivery(graph, pickup, dropoff, priority, item)
        if errors:
            result.errors.extend(errors)
            return {"status": "rejected", "errors": errors}
        result.actions.append(AgentAction("delivery", params))
        result.notes.append(
            f"Gemini called create_delivery_request(pickup={pickup!r}, dropoff={dropoff!r}, "
            f"priority={priority!r}, item={item!r})."
        )
        return {"status": "queued", **params, "priority": PRIORITY_LABELS[params["priority"]]}

    def set_corridor_status(department_a: str, department_b: str, blocked: bool) -> dict:
        """Mark the corridor between two neighbouring departments as blocked or open.

        Args:
            department_a: Department at one end of the corridor.
            department_b: Department at the other end of the corridor.
            blocked: True to close the corridor, False to reopen it.
        """
        params, errors = validate_corridor(graph, department_a, department_b, blocked)
        if errors:
            result.errors.extend(errors)
            return {"status": "rejected", "errors": errors}
        result.actions.append(AgentAction("corridor", params))
        result.notes.append(
            f"Gemini called set_corridor_status(department_a={department_a!r}, "
            f"department_b={department_b!r}, blocked={blocked!r})."
        )
        return {"status": "accepted", **params}

    def list_departments() -> dict:
        """Return the departments and corridors that exist in the hospital."""
        return {
            "departments": graph.departments(),
            "corridors": [
                {"between": [c["a"], c["b"]], "blocked": c["blocked"]} for c in graph.corridors()
            ],
        }

    return [create_delivery_request, set_corridor_status, list_departments]


def system_instruction(graph: HospitalGraph) -> str:
    return (
        "You are the dispatcher for ROBOCLEM, a simulated hospital delivery robot. "
        "Turn the operator's message into tool calls.\n"
        f"Departments: {', '.join(graph.departments())}.\n"
        "Rules:\n"
        "- Call create_delivery_request once for each delivery in the message.\n"
        "- Map common names to the department list (for example ER means Emergency Department, lab means Laboratory).\n"
        "- Never invent a department. If a place has no reasonable match, do not call a tool; say which place is unknown.\n"
        "- Priority is high for urgent, emergency, stat or life-critical requests, low for routine or "
        "non-urgent requests, and medium otherwise.\n"
        "- Call set_corridor_status only when the operator reports a corridor as blocked or reopened.\n"
        "- After the tool calls, reply with one short sentence explaining how you read the request."
    )


def interpret_with_gemini(text: str, graph: HospitalGraph, api_key: str, model: str = DEFAULT_MODEL) -> Interpretation:
    """Send the request to Gemini with function calling. Raises on API problems."""
    from google import genai
    from google.genai import types

    result = Interpretation(source="gemini")
    client = genai.Client(api_key=api_key)
    # A chat session is the SDK's recommended way to use automatic function
    # calling: it runs the tool, sends the result back and returns the final answer.
    chat = client.chats.create(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction(graph),
            tools=build_tools(graph, result),
            # Gemini 3 recommends its default temperature (1.0); low values can
            # degrade reasoning and tool selection on these models.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=6),
        ),
    )
    response = chat.send_message(text)
    try:
        result.reply = (response.text or "").strip()
    except Exception:
        result.reply = ""
    if not result.actions and not result.errors:
        result.errors.append(result.reply or "Gemini did not turn the message into a delivery request.")
    return result


# ------------------------------------------------------------------ offline

_HIGH = re.compile(
    r"\b(urgent(?:ly)?|emergency|stat|asap|immediately|critical|high[\s-]priority|top[\s-]priority|"
    r"right away|life[\s-]threatening|rush)\b"
)
_LOW = re.compile(
    r"\b(routine|low[\s-]priority|non[\s-]?urgent|not urgent|no rush|no hurry|when convenient|"
    r"when possible|whenever|when you can|later today)\b"
)
_MEDIUM = re.compile(r"\b(medium|normal|standard)[\s-]priority\b")

_TO_BEFORE = re.compile(
    r"(?:\b(?:to|into|toward|towards|for|deliver(?:ed)?\s+(?:to|at)|drop(?:ped)?(?:\s+it)?(?:\s+off)?\s+(?:at|to|in))"
    r"\s+(?:the\s+)?)$"
)
_FROM_BEFORE = re.compile(
    r"(?:\b(?:from|out of|at|in|pick(?:ed)?(?:\s+it)?\s+up\s+(?:at|from)|collect(?:ed)?\s+(?:at|from))\s+(?:the\s+)?)$"
)
_ITEM = re.compile(
    r"\b(?:take|deliver|bring|send|carry|transport|move|fetch|collect|get|pick up|needs?|requires?|wants?)\s+"
    r"(.+?)\s+(?:from|to|at|into|out of)\b"
)
_ITEM_NOISE = re.compile(
    r"\b(urgent(?:ly)?|emergency|stat|asap|immediately|critical|routine|please|some|the|an|a|"
    r"high|low|medium|normal|priority|non-urgent|right away)\b"
)
_CORRIDOR_WORD = re.compile(r"\b(corridor|hallway|passage|route|path)\b")
_OPEN_VERB = re.compile(r"\b(unblock(?:ed)?|reopen(?:ed)?|re-open(?:ed)?|open(?:ed)?|clear(?:ed)?)\b")
_BLOCK_VERB = re.compile(r"\b(block(?:ed)?|clos(?:e|ed)|obstruct(?:ed)?|shut)\b")
_STARTS_WITH_CORRIDOR_VERB = re.compile(r"^\s*(?:please\s+)?(block|unblock|close|reopen|re-open|open|clear)\b")


def _priority_from_text(residual: str) -> tuple[int, str]:
    low = _LOW.search(residual)
    if low:
        return 1, f"Priority Low: found the phrase '{low.group(0)}'."
    high = _HIGH.search(residual)
    if high:
        return 3, f"Priority High: found the keyword '{high.group(0)}'."
    medium = _MEDIUM.search(residual)
    if medium:
        return 2, f"Priority Medium: found the phrase '{medium.group(0)}'."
    return 2, "Priority Medium: no urgency keyword found, so the default applies."


def _without_spans(text: str, spans) -> str:
    chars = list(text)
    for start, end, _ in spans:
        for i in range(start, end):
            chars[i] = " "
    return "".join(chars)


def _parse_delivery_clause(clause: str, graph: HospitalGraph, result: Interpretation) -> None:
    lowered = clause.lower()
    mentions = graph.find_departments(clause)
    pickup = dropoff = None
    untagged: list[str] = []
    for start, _end, department in mentions:
        before = lowered[:start]
        if _TO_BEFORE.search(before) and dropoff is None:
            dropoff = department
        elif _FROM_BEFORE.search(before) and pickup is None:
            pickup = department
        else:
            untagged.append(department)
    # Departments without a preposition fill the missing roles in reading order.
    for department in untagged:
        if pickup is None and department != dropoff:
            pickup = department
        elif dropoff is None and department != pickup:
            dropoff = department

    if pickup is None or dropoff is None:
        found = ", ".join(d for _, _, d in mentions) or "none"
        result.errors.append(
            f"Could not find both a pickup and a destination in \"{clause.strip()}\" "
            f"(departments recognised: {found}). Try: \"Take <item> from <department> to <department>\"."
        )
        return

    priority, priority_note = _priority_from_text(_without_spans(lowered, mentions))

    item = DEFAULT_ITEM
    match = _ITEM.search(lowered)
    if match:
        candidate = _ITEM_NOISE.sub(" ", match.group(1))
        candidate = " ".join(candidate.split()).strip(" ,.-")
        if candidate and len(candidate) <= 60:
            item = candidate

    params, errors = validate_delivery(graph, pickup, dropoff, priority, item)
    if errors:
        result.errors.extend(errors)
        return
    result.actions.append(AgentAction("delivery", params))
    result.notes.append(
        f"Offline parser: pickup {params['pickup']}, destination {params['dropoff']}, item '{params['item']}'. "
        + priority_note
    )


def interpret_offline(text: str, graph: HospitalGraph) -> Interpretation:
    """Rule-based interpretation. Deterministic and needs no network."""
    result = Interpretation(source="offline")
    text = (text or "").strip()
    if not text:
        result.errors.append("The request is empty.")
        return result
    lowered = text.lower()

    is_corridor_command = bool(_STARTS_WITH_CORRIDOR_VERB.search(lowered)) or (
        bool(_CORRIDOR_WORD.search(lowered)) and bool(_OPEN_VERB.search(lowered) or _BLOCK_VERB.search(lowered))
    )
    if is_corridor_command:
        mentions = graph.find_departments(text)
        names = []
        for _, _, department in mentions:
            if department not in names:
                names.append(department)
        if len(names) < 2:
            result.errors.append(
                "A corridor command needs the two departments it connects, "
                "for example \"Block the corridor between Pharmacy and ICU\"."
            )
            return result
        blocked = not bool(_OPEN_VERB.search(lowered))
        params, errors = validate_corridor(graph, names[0], names[1], blocked)
        if errors:
            result.errors.extend(errors)
            return result
        result.actions.append(AgentAction("corridor", params))
        result.notes.append(
            f"Offline parser: corridor {params['a']} – {params['b']} set to "
            f"{'blocked' if blocked else 'open'}."
        )
        return result

    clauses = [c for c in re.split(r";|\n|\band then\b|\bthen\b|\balso\b", text) if c.strip()]
    for clause in clauses:
        _parse_delivery_clause(clause, graph, result)
    return result


# ------------------------------------------------------------------- facade


def interpret(
    text: str,
    graph: HospitalGraph,
    api_key: Optional[str] = None,
    use_gemini: bool = True,
    model: str = DEFAULT_MODEL,
) -> Interpretation:
    """Interpret an operator message, preferring Gemini and falling back offline."""
    text = (text or "").strip()
    if len(text) > MAX_REQUEST_CHARS:
        result = Interpretation(source="offline")
        result.errors.append(f"The request is too long (limit {MAX_REQUEST_CHARS} characters).")
        return result

    if use_gemini and api_key and text:
        try:
            return interpret_with_gemini(text, graph, api_key, model)
        except Exception as exc:  # missing SDK, bad key, rate limit, network failure
            reason = _redact(f"{type(exc).__name__}: {exc}", api_key)
            reason = " ".join(reason.split(" {")[0].split())[:160].rstrip(". ")
            result = interpret_offline(text, graph)
            result.fallback_reason = f"Gemini was unavailable ({reason}). The offline interpreter handled this request."
            return result

    result = interpret_offline(text, graph)
    if use_gemini and not api_key:
        result.fallback_reason = "No Gemini API key is configured, so the offline interpreter was used."
    return result
