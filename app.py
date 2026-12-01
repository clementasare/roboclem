"""ROBOCLEM dashboard.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
import math
from functools import wraps
import os
import time

import pandas as pd
import streamlit as st

from backend import agent, charts
from backend.database import DEFAULT_DB_PATH, TABLES, Database
from backend.experiments import CONFIGURATIONS, HORIZON, METRICS, SCENARIOS, format_value, run_evaluation
from backend.hospital_graph import HospitalGraph
from backend.live_map import smooth_hospital_map
from backend.robot_simulator import RobotState, SimConfig, Simulation
from backend.scheduler import PRIORITY_LABELS

st.set_page_config(page_title="ROBOCLEM Control Centre", layout="wide", initial_sidebar_state="expanded")

SIM_REFRESH_SECONDS = 0.50
SIM_STEP = 0.25  # small physical steps without excessive database transactions
MAX_WALL_STEP_SECONDS = 0.60  # cap catch-up after a UI stall; never teleport the marker
DEMO_SPEED = 12  # short corridors remain visible; normal deliveries stay under a minute
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}

CSS = """
<style>
:root {
  --bg: #0b0f19; --surface: #131c31; --surface-2: #18233d; --border: #24324f;
  --text: #f8fafc; --muted: #94a3b8; --cyan: #38bdf8; --green: #10b981; --amber: #f59e0b; --red: #ef4444;
}
html, body, .stApp, [data-testid="stAppViewContainer"] { background: var(--bg); color: var(--text); }
.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button {
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1440px; }
[data-testid="stHorizontalBlock"] { align-items: stretch; }
[class*="st-key-card_"] { min-width: 0; }
h1, h2, h3, h4 { color: var(--text); letter-spacing: -0.01em; }

[data-testid="stSidebar"] { background: #0e1525; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] h3 {
  font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em; color: var(--muted);
  margin: 1.1rem 0 0.2rem; font-weight: 600;
}

[data-testid="stMetric"] {
  background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px;
}
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.08em; }
[data-testid="stMetricValue"] { color: var(--text); font-size: 1.5rem; font-weight: 650; font-variant-numeric: tabular-nums; }

[class*="st-key-card"] {
  background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px 20px;
}
.card-title { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.12em; color: var(--muted); font-weight: 600; margin-bottom: 4px; }
.card-sub { color: var(--muted); font-size: 0.86rem; margin: -2px 0 8px; }

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  border-radius: 10px; border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font-weight: 600;
  transition: border-color .15s ease, background .15s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover { border-color: var(--cyan); color: var(--cyan); }
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible { outline: 2px solid var(--cyan); outline-offset: 2px; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: var(--cyan); color: #04111f; border-color: var(--cyan);
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover { background: #7dd3fc; color: #04111f; }

.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { color: var(--muted); padding: 10px 16px; font-weight: 600; }
.stTabs [aria-selected="true"] { color: var(--cyan); }
[data-testid="stForm"] { border: 0; padding: 0; }
[data-testid="stExpander"] details { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }

.rc-header { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-bottom: 14px; }
.rc-title { font-size: 1.9rem; font-weight: 750; letter-spacing: 0.04em; line-height: 1.1; }
.rc-title span { color: var(--cyan); }
.rc-subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; max-width: 70ch; }
.rc-chips { display: flex; gap: 8px; flex-wrap: wrap; }
.chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; font-size: 0.74rem;
  font-weight: 650; letter-spacing: 0.04em; border: 1px solid var(--border); color: var(--muted); background: var(--surface); white-space: nowrap; }
.chip.cyan { color: var(--cyan); border-color: rgba(56,189,248,.45); background: rgba(56,189,248,.08); }
.chip.green { color: var(--green); border-color: rgba(16,185,129,.45); background: rgba(16,185,129,.08); }
.chip.amber { color: var(--amber); border-color: rgba(245,158,11,.45); background: rgba(245,158,11,.08); }
.chip.red { color: #fca5a5; border-color: rgba(239,68,68,.5); background: rgba(239,68,68,.1); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }

.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; color: var(--muted); font-size: 0.8rem; margin-top: 2px; }
.legend i { display: inline-block; width: 22px; height: 4px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
.legend b { display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }

.robot { border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; background: var(--surface-2); margin-top: 10px; }
.robot-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
.robot-id { font-weight: 700; font-size: 1.02rem; }
.kv { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 8px 18px; margin-top: 10px; }
.kv div span { display: block; color: var(--muted); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em; }
.kv div { font-size: 0.9rem; overflow-wrap: anywhere; }
.bar { height: 6px; border-radius: 4px; background: #0b1222; margin-top: 12px; overflow: hidden; }
.bar > div { height: 100%; background: var(--cyan); border-radius: 4px; transition: width .5s linear; }
.bar-label { display: flex; justify-content: space-between; color: var(--muted); font-size: 0.76rem; margin-top: 5px; }

.task { border: 1px solid var(--border); border-left: 3px solid var(--cyan); border-radius: 10px; padding: 10px 12px; background: var(--surface-2); margin-bottom: 8px; }
.task.p3 { border-left-color: var(--red); } .task.p2 { border-left-color: var(--amber); } .task.p1 { border-left-color: var(--cyan); }
.task-head { display: flex; justify-content: space-between; gap: 8px; font-weight: 650; font-size: 0.92rem; }
.task-meta { color: var(--muted); font-size: 0.8rem; margin-top: 3px; }

.log { max-height: 640px; overflow-y: auto; border: 1px solid var(--border); border-radius: 12px; background: #0e1525; }
.log-row { display: grid; grid-template-columns: 118px 124px 1fr; gap: 12px; padding: 9px 14px; border-bottom: 1px solid #172138; font-size: 0.86rem; }
.log-row:last-child { border-bottom: 0; }
.log-time { color: var(--muted); font-family: ui-monospace, "JetBrains Mono", Menlo, monospace; font-size: 0.76rem; line-height: 1.5; }
.log-cat { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; padding: 2px 8px; border-radius: 6px; height: fit-content; width: fit-content; }
.log-detail { color: var(--muted); font-size: 0.78rem; margin-top: 3px; }
.empty { color: var(--muted); font-size: 0.88rem; padding: 18px 4px; }
@media (max-width: 760px) {
  .log-row { grid-template-columns: 1fr; gap: 4px; }
  .rc-title { font-size: 1.5rem; }
}
</style>
"""

CATEGORY_COLORS = {
    "REQUEST": "#38bdf8",
    "INTERPRETATION": "#a78bfa",
    "VALIDATION": "#f87171",
    "PRIORITY": "#f59e0b",
    "SCHEDULING": "#60a5fa",
    "ROUTE": "#2dd4bf",
    "MOVEMENT": "#94a3b8",
    "DISRUPTION": "#ef4444",
    "REPLAN": "#fb923c",
    "DELIVERY": "#10b981",
    "ENVIRONMENT": "#94a3b8",
    "BATTERY": "#34d399",
    "TRAFFIC": "#38bdf8",
    "SYSTEM": "#94a3b8",
}

SHORT_STATE = {
    RobotState.IDLE: "Standby",
    RobotState.TO_PICKUP: "To pickup",
    RobotState.LOADING: "Collecting",
    RobotState.TO_DROPOFF: "Delivering",
    RobotState.UNLOADING: "Handing over",
    RobotState.RETURNING: "Returning",
    RobotState.WAITING: "Waiting",
    RobotState.CHARGING: "Charging",
}

EXAMPLES = [
    "Take urgent medicine from Pharmacy to ICU",
    "Routine: bring dressings from storage to the ward",
    "The ER needs blood results from the lab immediately",
]

DEFAULTS = {
    "running": False,
    "speed": DEMO_SPEED,
    "_demo_speed_migrated": False,
    "_stability_revision": 4,
    "num_robots": 1,
    "cfg_policy": "priority",
    "cfg_alpha": 1.5,
    "cfg_beta": 0.01,
    "cfg_replanning": True,
    "cfg_reoptimise": True,
    "cfg_dock": True,
    "env_random": False,
    "env_rate": 0.5,
    "env_drift": False,
    "use_gemini": True,
    "session_api_key": "",
    "model": agent.DEFAULT_MODEL,
    "nl_text": "",
    "nl_priority": "Auto (from the text)",
    "feedback": [],
}

ss = st.session_state
for _key, _value in DEFAULTS.items():
    ss.setdefault(_key, _value)

# Migrate browser sessions that retained the now-restricted Gemini 2.5 default.
# Do this before the Model widget is created so Streamlit sees the new value.
if ss.get("_gemini_model_revision") != 2:
    if ss.get("model") in {"gemini-2.5-flash", "gemini-2.5-flash-001", "gemini-3.8-flash"}:
        ss.model = agent.DEFAULT_MODEL
    ss._gemini_model_revision = 2


# --------------------------------------------------------------------- utils


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def clock_text(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def corridor_label(a: str, b: str) -> str:
    return f"{a} – {b}"


@st.cache_resource
def get_db() -> Database:
    return Database(os.environ.get("ROBOCLEM_DB_PATH", DEFAULT_DB_PATH))


def current_config() -> SimConfig:
    return SimConfig(
        policy=ss.cfg_policy,
        alpha=float(ss.cfg_alpha),
        beta=float(ss.cfg_beta),
        replanning=bool(ss.cfg_replanning),
        reoptimise=bool(ss.cfg_reoptimise),
        return_to_dock=bool(ss.cfg_dock),
        random_disruptions=bool(ss.env_random),
        disruption_rate=float(ss.env_rate),
        congestion_drift=bool(ss.env_drift),
    )


def start_simulation(keep_layout: bool = False) -> None:
    db = get_db()
    if keep_layout and "sim" in ss:
        graph = ss.sim.graph.copy()
        for a, b in graph.blocked_corridors():
            graph.set_blocked(a, b, False)
        home = ss.sim.config.home
    else:
        graph = HospitalGraph.default()
        home = None
    config = current_config()
    if home:
        config.home = home
    ss.session_id = db.start_session("dashboard")
    ss.sim = Simulation(graph, config, num_robots=int(ss.num_robots), recorder=db.recorder(ss.session_id))
    ss.last_wall = None
    ss.feedback = []
    ss.last_settings = None


def advance_sim() -> None:
    """Advance the simulation once from the dedicated clock fragment."""
    now = time.monotonic()
    last = ss.get("last_wall")
    ss.last_wall = now
    if not ss.running or last is None:
        if get_db().pending_writes:
            get_db().flush()
        return
    elapsed = max(0.0, now - last)
    sim_dt = min(elapsed, MAX_WALL_STEP_SECONDS) * float(ss.speed)
    steps = max(1, math.ceil(sim_dt / SIM_STEP))
    for _ in range(steps):
        ss.sim.step(sim_dt / steps)
    get_db().flush()


def api_key() -> tuple[str | None, str]:
    typed = str(ss.get("session_api_key", "")).strip()
    if typed:
        return typed, "key entered for this session"
    try:
        for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            if name in st.secrets and str(st.secrets[name]).strip():
                return str(st.secrets[name]).strip(), "Streamlit secrets"
    except Exception:
        pass  # no secrets file present
    env = agent.key_from_environment()
    if env:
        return env, "environment variable or .env file"
    return None, ""


# ----------------------------------------------------------------- callbacks


def callback_guard(fn):
    """Keep a failed UI action from aborting the whole Streamlit rerun."""
    @wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            ss.feedback = [("error", f"That action failed safely ({type(exc).__name__}): {exc}")]
            # Reset the wall clock so a slow/failing action cannot trigger a
            # giant catch-up step the next time the simulation fragment runs.
            ss.last_wall = time.monotonic()
            return None
    return wrapped


@callback_guard
def cb_reset(keep_layout: bool) -> None:
    ss.running = False
    start_simulation(keep_layout=keep_layout)


@callback_guard
def cb_preset(name: str) -> None:
    if name == "baseline":
        ss.cfg_policy, ss.cfg_alpha, ss.cfg_replanning, ss.cfg_reoptimise = "fifo", 0.0, False, False
    else:
        ss.cfg_policy, ss.cfg_alpha, ss.cfg_beta, ss.cfg_replanning, ss.cfg_reoptimise = "priority", 1.5, 0.01, True, True


@callback_guard
def cb_step(seconds: float) -> None:
    for _ in range(int(seconds / SIM_STEP)):
        ss.sim.step(SIM_STEP)
    get_db().flush()


@callback_guard
def cb_toggle_corridor(a: str, b: str) -> None:
    sim: Simulation = ss.sim
    if not sim.graph.has_corridor(a, b):
        return
    if sim.graph.is_blocked(a, b):
        sim.unblock_corridor(a, b, cause="operator")
    else:
        sim.block_corridor(a, b, cause="operator")


@callback_guard
def cb_random_disruption() -> None:
    if ss.sim.trigger_random_disruption(cause="operator-triggered disruption") is None:
        ss.feedback = [("warning", "No corridor can be closed without cutting a department off.")]


@callback_guard
def cb_cancel_task() -> None:
    choice = ss.get("cancel_choice")
    if choice is not None:
        ss.sim.cancel_task(int(choice))
        ss.cancel_choice = None


@callback_guard
def cb_example(text: str) -> None:
    ss.nl_text = text


def apply_interpretation(result: agent.Interpretation, text: str, override: int | None) -> list[tuple[str, str]]:
    sim: Simulation = ss.sim
    feedback: list[tuple[str, str]] = []
    reader = f"Gemini ({ss.model})" if result.source == "gemini" else "the offline interpreter"
    sim.log_note(
        "INTERPRETATION",
        f"Request read by {reader}: \"{text}\"",
        detail=" ".join(result.notes + ([f"Model reply: {result.reply}"] if result.reply else [])),
    )
    if result.fallback_reason:
        sim.log_note("INTERPRETATION", result.fallback_reason)
        feedback.append(("info", result.fallback_reason))

    for action in result.actions:
        if action.kind == "delivery":
            params = dict(action.params)
            if override is not None and override != params["priority"]:
                sim.log_note(
                    "PRIORITY",
                    f"Operator override: priority set to {PRIORITY_LABELS[override]} "
                    f"(the interpreter suggested {PRIORITY_LABELS[params['priority']]}).",
                )
                params["priority"] = override
            try:
                task = sim.submit_task(source=result.source, request_text=text, **params)
            except ValueError as exc:
                sim.log_note("VALIDATION", f"Request rejected: {exc}")
                feedback.append(("error", str(exc)))
                continue
            feedback.append(
                ("success", f"Task #{task.id} queued: {task.item}, {task.pickup} to {task.dropoff}, {task.priority_label} priority.")
            )
        elif action.kind == "corridor":
            a, b, blocked = action.params["a"], action.params["b"], action.params["blocked"]
            changed = sim.block_corridor(a, b, cause="operator request") if blocked else sim.unblock_corridor(a, b, cause="operator request")
            state = "blocked" if blocked else "reopened"
            feedback.append(("success" if changed else "info", f"Corridor {corridor_label(a, b)} {state if changed else 'was already ' + ('blocked' if blocked else 'open')}."))

    for error in result.errors:
        sim.log_note("VALIDATION", f"Request rejected: {error}")
        feedback.append(("error", error))
    return feedback


@callback_guard
def cb_submit_request() -> None:
    text = str(ss.nl_text).strip()
    if not text:
        ss.feedback = [("error", "Type a request first, for example: Take urgent medicine from Pharmacy to ICU.")]
        return
    override = {"High": 3, "Medium": 2, "Low": 1}.get(ss.nl_priority)
    key, _ = api_key()
    result = agent.interpret(text, ss.sim.graph, api_key=key, use_gemini=bool(ss.use_gemini), model=ss.model)
    ss.feedback = apply_interpretation(result, text, override)
    if any(a.kind == "delivery" for a in result.actions):
        ss.nl_text = ""
        ss.running = True
        # Put the first assignment on screen immediately instead of waiting for
        # the next live-fragment interval.
        ss.sim.step(0.01)
        ss.last_wall = time.monotonic()
        get_db().flush()


@callback_guard
def cb_manual_request() -> None:
    sim: Simulation = ss.sim
    try:
        task = sim.submit_task(ss.man_pickup, ss.man_dropoff, ss.man_priority, ss.man_item or "medical supplies", source="manual")
    except ValueError as exc:
        sim.log_note("VALIDATION", f"Manual request rejected: {exc}")
        ss.feedback = [("error", str(exc))]
        return
    ss.feedback = [("success", f"Task #{task.id} queued: {task.item}, {task.pickup} to {task.dropoff}, {task.priority_label} priority.")]
    ss.running = True
    ss.sim.step(0.01)
    ss.last_wall = time.monotonic()
    get_db().flush()


# -------------------------------------------------------------------- set-up

st.markdown(CSS, unsafe_allow_html=True)
if "sim" not in ss:
    start_simulation()
sim: Simulation = ss.sim
db = get_db()


# ------------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown("### Simulation")
    st.toggle("Run simulation", key="running", help="Starts the clock. Submitting a delivery also starts it.")
    if ss.get("_stability_revision") != 4:
        # Migrate open browser sessions exactly once to the current demo clock.
        ss.speed = DEMO_SPEED
        ss._stability_revision = 4
        ss._demo_speed_migrated = True
    if ss.speed not in (8, 12, 16, 20):
        ss.speed = DEMO_SPEED
    st.select_slider(
        "Demo speed (simulated seconds per real second)",
        options=[8, 12, 16, 20],
        key="speed",
        help="The physical robot keeps one speed on all corridors. Playback compresses simulated time.",
    )
    st.caption("Default 12× demo pace: the same speed on every corridor. Longer corridors take proportionally longer; congestion changes the route, not speed.")
    c1, c2 = st.columns(2)
    c1.button("Step 10 s", on_click=cb_step, args=(10.0,), width="stretch", help="Advance the clock by ten simulated seconds.")
    c2.button("Reset", on_click=cb_reset, args=(True,), width="stretch", help="Clear tasks and reopen corridors. Keeps the layout.")
    st.number_input("Robots (applied on reset)", min_value=1, max_value=3, step=1, key="num_robots",
                    help="Choose 1–3 robots, then press Reset to create that fleet. Multiple requests are assigned to free robots.")
    st.caption("To run a fleet: choose 2 or 3 above, click Reset, then submit several deliveries. Each robot is shown in Robot monitoring below the map; the activity log records its ID.")
    st.caption("Battery model: 500 Wh capacity, 1 Wh/m movement use, 15% return reserve, and 12.5 Wh/s charging. Each undirected corridor admits one robot; others wait at a department.")

    st.markdown("### Planner")
    p1, p2 = st.columns(2)
    p1.button("Proposed", on_click=cb_preset, args=("proposed",), width="stretch", help="Priority scheduling, congestion-aware routing, replanning.")
    p2.button("Baseline", on_click=cb_preset, args=("baseline",), width="stretch", help="FIFO scheduling, shortest distance, no replanning.")
    st.selectbox("Scheduling policy", ["priority", "fifo"], key="cfg_policy",
                 format_func=lambda v: "Priority score S = P + βW" if v == "priority" else "First in, first out")
    st.slider("Congestion weight α", 0.0, 3.0, step=0.1, key="cfg_alpha",
              help="Route cost C(e) = D(e) × (1 + α G(e)). Zero means shortest distance only.")
    st.slider("Waiting weight β (per second)", 0.0, 0.05, step=0.005, format="%.3f", key="cfg_beta",
              help="Score S = P + βW. Higher values let long-waiting tasks overtake urgent ones sooner.")
    st.toggle("Dynamic replanning", key="cfg_replanning", help="Recompute the route when a corridor on it is blocked.")
    st.toggle("Re-route when congestion changes", key="cfg_reoptimise")
    st.toggle("Return to dock when idle", key="cfg_dock")

    st.markdown("### Environment")
    corridors = sim.graph.corridors()
    labels = [corridor_label(c["a"], c["b"]) for c in corridors]
    if ss.get("env_corridor") not in labels:
        ss.pop("env_corridor", None)
    if labels:
        chosen = st.selectbox("Corridor", labels, key="env_corridor")
        corridor = corridors[labels.index(chosen)]
        ca, cb = corridor["a"], corridor["b"]
        st.button(
            "Reopen corridor" if corridor["blocked"] else "Block corridor",
            on_click=cb_toggle_corridor, args=(ca, cb), width="stretch",
            type="secondary" if corridor["blocked"] else "primary",
        )
        with st.form("congestion_form", border=False):
            level = st.slider("Congestion on this corridor (%)", 0, 100, int(round(corridor["congestion"] * 100)), step=5)
            if st.form_submit_button("Set congestion", width="stretch"):
                sim.set_congestion(ca, cb, level / 100.0)
                st.rerun()
    st.button("Trigger random disruption", on_click=cb_random_disruption, width="stretch",
              help="Closes one random corridor for 45 to 150 simulated seconds.")
    st.toggle("Random disruption mode", key="env_random", help="Corridors close at random while the simulation runs.")
    st.slider("Disruptions per simulated minute", 0.1, 2.0, step=0.1, key="env_rate", disabled=not ss.env_random)
    st.toggle("Congestion drifts over time", key="env_drift")
    st.button("Restore default layout", on_click=cb_reset, args=(False,), width="stretch",
              help="Discard layout edits and start again with the default hospital.")

    st.markdown("### Gemini API")
    key_value, key_origin = api_key()
    st.toggle("Use Gemini when a key is available", key="use_gemini")
    if key_value and ss.use_gemini:
        st.markdown(f'<span class="chip green"><span class="dot"></span>Gemini key detected</span>', unsafe_allow_html=True)
        st.caption(f"Key source: {key_origin}. This confirms the key is loaded; the first request checks model access.")
    else:
        st.markdown('<span class="chip amber"><span class="dot"></span>Offline interpreter</span>', unsafe_allow_html=True)
        st.caption("No key in use. Requests are read by the built-in rule-based parser.")
    st.text_input("API key for this session", type="password", key="session_api_key",
                  help="Kept in memory for this browser session only. It is never written to disk or to the database.")
    st.text_input("Model", key="model", help="Default: gemini-3.5-flash-lite. Gemini 2.5 access is restricted for new projects and can return 404 even when the API key is valid.")

# Push the sidebar settings into the running simulation.
settings = current_config()
settings.home = sim.config.home
snapshot = (settings.policy, settings.alpha, settings.beta, settings.replanning, settings.reoptimise)
if ss.get("last_settings") is not None and ss.last_settings != snapshot:
    sim.log_note(
        "SYSTEM",
        f"Planner settings changed: policy {settings.policy}, α = {settings.alpha:g}, β = {settings.beta:g}, "
        f"replanning {'on' if settings.replanning else 'off'}, congestion re-routing {'on' if settings.reoptimise else 'off'}.",
    )
ss.last_settings = snapshot
sim.config = settings
for robot in sim.robots:
    robot.home = settings.home


# -------------------------------------------------------------------- header

mode_chip = '<span class="chip green"><span class="dot"></span>RUNNING</span>' if ss.running else '<span class="chip"><span class="dot"></span>PAUSED</span>'
plan_chip = (
    '<span class="chip cyan">PRIORITY SCHEDULING</span>' if settings.policy == "priority" else '<span class="chip">FIFO SCHEDULING</span>'
)
route_chip = f'<span class="chip cyan">CONGESTION-AWARE α = {settings.alpha:g}</span>' if settings.alpha > 0 else '<span class="chip">SHORTEST DISTANCE</span>'
replan_chip = '<span class="chip cyan">REPLANNING ON</span>' if settings.replanning else '<span class="chip amber">REPLANNING OFF</span>'
st.markdown(
    f"""
    <div class="rc-header">
      <div>
        <div class="rc-title">ROBO<span>CLEM</span></div>
        <div class="rc-subtitle">Hospital delivery robot planning and navigation simulator. Software-only simulation with fictional data; not a clinical system.</div>
      </div>
      <div class="rc-chips">{mode_chip}{plan_chip}{route_chip}{replan_chip}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------- live sections


def render_metrics() -> None:
    sim: Simulation = ss.sim
    m = sim.metrics()
    cols = st.columns(7)
    cols[0].metric("Sim clock", clock_text(sim.clock))
    if len(sim.robots) == 1:
        robot = sim.robots[0]
        label = "Replanning" if robot.hold_reason == "replan" and robot.hold_remaining > 0 else SHORT_STATE[robot.state]
        cols[1].metric(f"Robot {robot.id}", label.replace("Returning", "To dock").replace("Travelling to pickup", "To pickup").replace("Travelling to destination", "Delivering"))
    else:
        busy = sum(1 for r in sim.robots if r.state != RobotState.IDLE)
        cols[1].metric("Robots busy", f"{busy} / {len(sim.robots)}")
    cols[2].metric("Pending", m["tasks_pending"])
    cols[3].metric("In progress", m["tasks_active"])
    cols[4].metric("Completed", m["tasks_completed"])
    cols[5].metric("Avg delivery", "n/a" if m["avg_delivery_time"] is None else f"{m['avg_delivery_time']:.0f} s")
    cols[6].metric("Blocked corridors", len(sim.graph.blocked_corridors()))
    database = get_db()
    if database.storage_warning:
        st.warning(f"{database.storage_warning} ({database.pending_writes} changes waiting)")


def robot_card(sim: Simulation, robot) -> str:
    if robot.state == RobotState.WAITING or (robot.hold_reason == "replan" and robot.hold_remaining > 0) or robot.retreating:
        tone = "amber"
    elif robot.state == RobotState.IDLE:
        tone = ""
    else:
        tone = "cyan"
    task = robot.task
    if task:
        task_text = f"#{task.id} · {esc(task.item)} · {esc(task.priority_label)} priority"
        legs = f"{esc(task.pickup)} → {esc(task.dropoff)}"
    else:
        task_text, legs = "None", "–"
    remaining = sim.remaining_distance(robot) if robot.state != RobotState.IDLE else 0.0
    total = robot.leg_done + remaining
    percent = 0 if total <= 0 or robot.state == RobotState.IDLE else min(100, round(100 * robot.leg_done / total))
    if robot.state in (RobotState.LOADING, RobotState.UNLOADING):
        percent = 100
    heading = esc(robot.target) if robot.target else "–"
    route = " → ".join(esc(n) for n in robot.route) if robot.route and robot.state != RobotState.IDLE else "–"
    battery_percent = max(0, min(100, float(robot.battery_percent)))
    return f"""
    <div class="robot">
      <div class="robot-top">
        <div class="robot-id">Robot {esc(robot.id)}</div>
        <span class="chip {tone}"><span class="dot"></span>{esc(robot.status_text)}</span>
      </div>
      <div class="kv">
        <div><span>Position</span>{esc(sim.location_text(robot))}</div>
        <div><span>Heading to</span>{heading}</div>
        <div><span>Current task</span>{task_text}</div>
        <div><span>Pickup → destination</span>{legs}</div>
        <div><span>Remaining route</span>{route}</div>
        <div><span>Battery</span>{robot.battery_wh:.0f} / {robot._battery_capacity_wh:.0f} Wh · {battery_percent:.0f}%</div>
        <div><span>Energy totals</span>{robot.energy_consumed_wh:.0f} Wh used · {robot.energy_charged_wh:.0f} Wh charged</div>
        <div><span>Totals</span>{robot.total_distance:.0f} m · {robot.deliveries_completed} deliveries</div>
      </div>
      <div class="bar" role="progressbar" aria-valuenow="{percent}" aria-valuemin="0" aria-valuemax="100" aria-label="Progress on current leg"><div style="width:{percent}%"></div></div>
      <div class="bar-label"><span>Progress on current leg</span><span>{percent}% · {remaining:.0f} m to go</span></div>
      <div class="bar" role="progressbar" aria-valuenow="{battery_percent:.0f}" aria-valuemin="0" aria-valuemax="100" aria-label="Battery level"><div style="width:{battery_percent:.0f}%;background:var(--green)"></div></div>
      <div class="bar-label"><span>Battery level</span><span>{battery_percent:.0f}%</span></div>
    </div>
    """


def render_map() -> None:
    sim: Simulation = ss.sim
    try:
        smooth_hospital_map(sim, playback_speed=float(ss.speed), running=bool(ss.running), run_id=ss.session_id)
    except Exception as exc:
        st.warning(f"The live map could not render; simulation controls remain available. ({type(exc).__name__}: {exc})")
    st.markdown('<div class="card-title" style="margin-top:14px">Robot monitoring</div>', unsafe_allow_html=True)
    st.markdown("".join(robot_card(sim, r) for r in sim.robots), unsafe_allow_html=True)
    st.caption(
        "The marker moves continuously between simulated positions at 60 frames per second. "
        "The corridor model and every route are still calculated by Python."
    )


def render_queue() -> None:
    sim: Simulation = ss.sim
    pending, active, done = sim.pending_tasks(), sim.active_tasks(), sim.completed_tasks()
    st.markdown(
        f'<div class="rc-chips" style="margin-bottom:8px"><span class="chip amber">{len(pending)} pending</span>'
        f'<span class="chip cyan">{len(active)} active</span><span class="chip green">{len(done)} completed</span></div>',
        unsafe_allow_html=True,
    )
    tab_pending, tab_active, tab_done = st.tabs(["Pending", "Active", "Completed"])

    with tab_pending:
        if not pending:
            st.markdown('<div class="empty">The queue is empty. Submit a request above.</div>', unsafe_allow_html=True)
        else:
            ranked = sim.scheduler.rank(pending, sim.clock)
            frame = pd.DataFrame(
                {
                    "Next": range(1, len(ranked) + 1),
                    "Task": [f"#{s.task.id}" for s in ranked],
                    "Priority": [s.task.priority_label for s in ranked],
                    "Item": [s.task.item for s in ranked],
                    "From": [s.task.pickup for s in ranked],
                    "To": [s.task.dropoff for s in ranked],
                    "Waited (s)": [round(s.waiting) for s in ranked],
                    "Score S": [round(s.score, 2) for s in ranked],
                }
            )
            st.dataframe(frame, hide_index=True, width="stretch")
            rule = "S = P + βW, highest first" if sim.config.policy == "priority" else "arrival order (FIFO); the score is shown for reference only"
            st.caption(f"Order follows {rule}.")
            c1, c2 = st.columns([2, 1])
            target = c1.selectbox("Cancel a pending task", [t.id for t in pending], index=None, placeholder="Choose a task",
                                  format_func=lambda i: f"Task #{i}", label_visibility="collapsed", key="cancel_choice")
            c2.button("Cancel task", width="stretch", disabled=target is None, on_click=cb_cancel_task)

    with tab_active:
        if not active:
            st.markdown('<div class="empty">No delivery is in progress.</div>', unsafe_allow_html=True)
        for task in active:
            stage = "Robot heading to pickup" if task.status == "assigned" else "Item on board, heading to destination"
            st.markdown(
                f"""<div class="task p{task.priority}">
                <div class="task-head"><span>#{task.id} · {esc(task.item)}</span><span>{esc(task.priority_label)}</span></div>
                <div class="task-meta">{esc(task.pickup)} → {esc(task.dropoff)} · {esc(task.robot_id)} · {stage}</div>
                <div class="task-meta">Waited {task.waiting_time(sim.clock):.0f} s · {task.distance:.0f} m so far · {task.replans} replan(s)</div>
                </div>""",
                unsafe_allow_html=True,
            )

    with tab_done:
        if not done:
            st.markdown('<div class="empty">Completed deliveries will be listed here.</div>', unsafe_allow_html=True)
        else:
            rows = sorted(done, key=lambda t: t.completed_at, reverse=True)
            frame = pd.DataFrame(
                {
                    "Task": [f"#{t.id}" for t in rows],
                    "Priority": [t.priority_label for t in rows],
                    "Item": [t.item for t in rows],
                    "From": [t.pickup for t in rows],
                    "To": [t.dropoff for t in rows],
                    "Waited (s)": [round(t.waiting_time(sim.clock)) for t in rows],
                    "Delivery (s)": [round(t.delivery_time) for t in rows],
                    "Distance (m)": [round(t.distance) for t in rows],
                    "Replans": [t.replans for t in rows],
                }
            )
            st.dataframe(frame, hide_index=True, width="stretch")


def render_log() -> None:
    sim: Simulation = ss.sim
    c1, c2, c3 = st.columns([2.2, 1.6, 1])
    categories = c1.multiselect("Categories", list(CATEGORY_COLORS), default=[], placeholder="All categories", key="log_categories")
    query = c2.text_input("Search", placeholder="Task number, corridor, robot…", key="log_query").strip().lower()
    events = sim.events
    frame = pd.DataFrame([e.__dict__ for e in events])
    c3.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8"), file_name="roboclem_activity_log.csv",
                       mime="text/csv", width="stretch", on_click="ignore")
    shown = [
        e for e in reversed(events)
        if (not categories or e.category in categories)
        and (not query or query in e.message.lower() or query in e.detail.lower() or query == f"#{e.task_id}")
    ]
    if not shown:
        st.markdown('<div class="empty">No log entries match the current filter.</div>', unsafe_allow_html=True)
        return
    rows = []
    for event in shown[:200]:
        color = CATEGORY_COLORS.get(event.category, "#94a3b8")
        detail = f'<div class="log-detail">{esc(event.detail)}</div>' if event.detail else ""
        wall = event.wall_time.split("T")[-1]
        rows.append(
            f'<div class="log-row"><div class="log-time">T+{clock_text(event.sim_time)}<br>{esc(wall)}</div>'
            f'<div><div class="log-cat" style="color:{color};background:{color}1f;border:1px solid {color}55">{esc(event.category)}</div></div>'
            f"<div>{esc(event.message)}{detail}</div></div>"
        )
    st.markdown(f'<div class="log">{"".join(rows)}</div>', unsafe_allow_html=True)
    st.caption(f"Showing {min(len(shown), 200)} of {len(shown)} matching entries, newest first. T+ is simulated time; the second line is local clock time.")


def render_analytics() -> None:
    sim: Simulation = ss.sim
    m = sim.metrics()
    records = [t.as_record(sim.clock) for t in sim.tasks.values()]

    def show(value, suffix="", digits=0):
        return "n/a" if value is None else f"{value:.{digits}f}{suffix}"

    cols = st.columns(8)
    cols[0].metric("Completion rate", "n/a" if m["completion_rate"] is None else f"{m['completion_rate']:.0%}")
    cols[1].metric("Avg delivery time", show(m["avg_delivery_time"], " s"))
    cols[2].metric("Avg waiting time", show(m["avg_waiting_time"], " s"))
    cols[3].metric("Total distance", show(m["total_distance"], " m"))
    cols[4].metric("Energy used", show(m["total_energy_consumed_wh"], " Wh", 1))
    cols[5].metric("Energy charged", show(m["total_energy_charged_wh"], " Wh", 1))
    cols[6].metric("Blockages met", m["disruption_encounters"])
    cols[7].metric("Avg recovery time", show(m["avg_recovery_time"], " s", 1))
    left, right = st.columns(2)
    left.plotly_chart(charts.delivery_time_chart(records), width="stretch", key="chart_delivery", config=PLOT_CONFIG)
    right.plotly_chart(charts.distance_chart(records), width="stretch", key="chart_distance", config=PLOT_CONFIG)
    a, b, c = st.columns(3)
    a.plotly_chart(charts.status_chart(records), width="stretch", key="chart_status", config=PLOT_CONFIG)
    b.plotly_chart(charts.waiting_chart(records), width="stretch", key="chart_waiting", config=PLOT_CONFIG)
    c.plotly_chart(charts.recovery_chart(sim.replan_records), width="stretch", key="chart_recovery", config=PLOT_CONFIG)
    st.caption(
        "Figures cover the current session. Delivery time runs from request to hand-over; waiting time from request to "
        "assignment; recovery time is how long a robot was stopped or reversing after meeting a blocked corridor "
        "(zero when it rerouted without stopping)."
    )


# ------------------------------------------------------------ static sections


def render_request_panel() -> None:
    sim: Simulation = ss.sim
    st.markdown('<div class="card-title">New delivery request</div>', unsafe_allow_html=True)
    with st.form("nl_form", border=False):
        st.text_area("Describe the delivery in plain language", key="nl_text", height=90, max_chars=agent.MAX_REQUEST_CHARS,
                     placeholder="Take urgent medicine from Pharmacy to ICU")
        st.selectbox("Priority", ["Auto (from the text)", "High", "Medium", "Low"], key="nl_priority",
                     help="Auto lets the interpreter decide from words such as urgent or routine.")
        st.form_submit_button("Submit request", type="primary", width="stretch", on_click=cb_submit_request)
    for kind, message in ss.feedback:
        getattr(st, kind)(message)
    with st.expander("Example requests"):
        for index, example in enumerate(EXAMPLES):
            st.button(example, key=f"example_{index}", on_click=cb_example, args=(example,), width="stretch")
        st.caption('Corridor reports also work, for example "Block the corridor between Pharmacy and ICU".')
    with st.expander("Manual entry (no interpreter)"):
        departments = sim.graph.departments()
        with st.form("manual_form", border=False):
            st.selectbox("Pickup", departments, key="man_pickup")
            st.selectbox("Destination", departments, index=min(1, len(departments) - 1), key="man_dropoff")
            st.text_input("Item", key="man_item", placeholder="medical supplies", max_chars=80)
            st.selectbox("Priority level", [3, 2, 1], format_func=lambda v: f"{PRIORITY_LABELS[v]} (P = {v})", index=1, key="man_priority")
            st.form_submit_button("Queue delivery", width="stretch", on_click=cb_manual_request)


def render_environment() -> None:
    sim: Simulation = ss.sim
    graph = sim.graph
    left, right = st.columns([1.5, 1])
    with left:
        with st.container(key="card_corridors"):
            st.markdown('<div class="card-title">Corridors</div><div class="card-sub">Edit length, congestion or status, then apply. Changes take effect immediately, including while a robot is moving.</div>', unsafe_allow_html=True)
            corridors = graph.corridors()
            frame = pd.DataFrame(
                {
                    "From": [c["a"] for c in corridors],
                    "To": [c["b"] for c in corridors],
                    "Distance (m)": [float(c["distance"]) for c in corridors],
                    "Congestion (%)": [int(round(c["congestion"] * 100)) for c in corridors],
                    "Blocked": [bool(c["blocked"]) for c in corridors],
                }
            )
            with st.form("corridor_form", border=False):
                edited = st.data_editor(
                    frame,
                    hide_index=True,
                    width="stretch",
                    disabled=["From", "To"],
                    key=f"corridor_editor_{graph.version}",
                    column_config={
                        "Distance (m)": st.column_config.NumberColumn(min_value=1.0, max_value=500.0, step=1.0, format="%.0f"),
                        "Congestion (%)": st.column_config.NumberColumn(min_value=0, max_value=100, step=5),
                    },
                )
                if st.form_submit_button("Apply corridor changes", type="primary"):
                    problems = []
                    for row in edited.to_dict("records"):
                        a, b = row["From"], row["To"]
                        if not graph.has_corridor(a, b):
                            continue
                        try:
                            if row["Distance (m)"] is None or float(row["Distance (m)"]) <= 0:
                                raise ValueError(f"{corridor_label(a, b)}: distance must be greater than zero.")
                            graph.set_distance(a, b, float(row["Distance (m)"]))
                            sim.set_congestion(a, b, float(row["Congestion (%)"] or 0) / 100.0)
                            if bool(row["Blocked"]) and not graph.is_blocked(a, b):
                                sim.block_corridor(a, b, cause="operator")
                            elif not bool(row["Blocked"]) and graph.is_blocked(a, b):
                                sim.unblock_corridor(a, b, cause="operator")
                        except (ValueError, TypeError) as exc:
                            problems.append(str(exc))
                    if problems:
                        for problem in problems:
                            st.error(problem)
                    else:
                        st.rerun()

    with right:
        with st.container(key="card_layout"):
            quiet = sim.is_quiet()
            st.markdown('<div class="card-title">Layout</div>', unsafe_allow_html=True)
            if not quiet:
                st.info("Departments and corridors can be added or removed once all deliveries are finished and the robot is on standby.")
            departments = graph.departments()
            with st.expander("Add a department"):
                with st.form("add_department", border=False, clear_on_submit=True):
                    name = st.text_input("Name", max_chars=40)
                    x1, x2 = st.columns(2)
                    x = x1.number_input("Map x (m)", value=66.0, step=2.0)
                    y = x2.number_input("Map y (m)", value=-56.0, step=2.0)
                    st.caption("The default floor spans x 0 to 102 and y -30 to 30; the map expands to fit added departments. A new department needs at least one corridor before it can be reached.")
                    if st.form_submit_button("Add department", disabled=not quiet):
                        try:
                            graph.add_department(name, x, y)
                            sim.log_note("ENVIRONMENT", f"Department {name.strip()} added to the map.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
            with st.expander("Add a corridor"):
                with st.form("add_corridor", border=False):
                    a = st.selectbox("From", departments, key="new_corridor_a")
                    b = st.selectbox("To", departments, index=min(1, len(departments) - 1), key="new_corridor_b")
                    d1, d2 = st.columns(2)
                    distance = d1.number_input("Distance (m)", min_value=1.0, max_value=500.0, value=40.0, step=1.0)
                    congestion = d2.number_input("Congestion (%)", min_value=0, max_value=100, value=20, step=5)
                    if st.form_submit_button("Add corridor", disabled=not quiet):
                        try:
                            graph.add_corridor(a, b, distance, congestion / 100.0)
                            sim.log_note("ENVIRONMENT", f"Corridor {corridor_label(a, b)} added ({distance:.0f} m).")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
            with st.expander("Remove a corridor or department"):
                labels = [corridor_label(c["a"], c["b"]) for c in corridors]
                with st.form("remove_corridor", border=False):
                    pick = st.selectbox("Corridor", labels, index=None, placeholder="Choose a corridor")
                    if st.form_submit_button("Remove corridor", disabled=not quiet) and pick:
                        target = corridors[labels.index(pick)]
                        graph.remove_corridor(target["a"], target["b"])
                        sim.log_note("ENVIRONMENT", f"Corridor {pick} removed from the map.")
                        st.rerun()
                with st.form("remove_department", border=False):
                    removable = [d for d in departments if d != sim.config.home and all(r.node != d for r in sim.robots)]
                    victim = st.selectbox("Department", removable, index=None, placeholder="Choose a department")
                    st.caption(f"The dock ({sim.config.home}) cannot be removed.")
                    if st.form_submit_button("Remove department", disabled=not quiet) and victim:
                        if len(departments) <= 2:
                            st.error("At least two departments are required.")
                        else:
                            graph.remove_department(victim)
                            sim.log_note("ENVIRONMENT", f"Department {victim} and its corridors removed from the map.")
                            st.rerun()
            st.caption(f"{len(departments)} departments, {len(corridors)} corridors, {len(graph.blocked_corridors())} blocked.")


def render_experiments() -> None:
    st.markdown(
        '<div class="card-sub" style="max-width:95ch">Runs three seeded scenarios against both configurations. For each seed the two '
        "configurations receive identical requests, congestion and blockages, so differences come from the decision logic alone. "
        f"One robot, {HORIZON:.0f} s horizon per run. Requests arrive faster than one robot can serve them, so a queue builds up.</div>",
        unsafe_allow_html=True,
    )
    c1, c2, _ = st.columns([1, 1, 3])
    seeds = c1.number_input("Seeds per scenario", min_value=3, max_value=50, value=10, step=1)
    c2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if c2.button("Run evaluation", type="primary", width="stretch"):
        bar = st.progress(0.0, text="Running scenarios…")
        rows = run_evaluation(int(seeds), progress=lambda f: bar.progress(f, text="Running scenarios…"))
        bar.empty()
        get_db().save_experiment(rows, int(seeds))
        ss.exp_rows, ss.exp_note = rows, f"Run just now with {int(seeds)} seeds per scenario."

    rows = ss.get("exp_rows")
    note = ss.get("exp_note", "")
    if not rows:
        stamp, stored = get_db().latest_experiment()
        if stored:
            rows, note = stored, f"Most recent stored run: {stamp}, {stored[0].get('seeds', '?')} seeds per scenario."
    if not rows:
        st.markdown('<div class="empty">No evaluation has been run yet. Results are saved to Roboclem.db.</div>', unsafe_allow_html=True)
        return

    st.caption(note)
    for scenario, title in SCENARIOS.items():
        base = next((r for r in rows if r["scenario"] == scenario and r["configuration"] == "baseline"), None)
        prop = next((r for r in rows if r["scenario"] == scenario and r["configuration"] == "proposed"), None)
        if not base or not prop:
            continue
        table = []
        for key, (label, unit, lower_is_better) in METRICS.items():
            b, p = base.get(key), prop.get(key)
            if b is None and p is None:
                continue
            change = "–"
            if b is not None and p is not None:
                if key == "completion_rate":
                    diff = (p - b) * 100
                    change = "no change" if abs(diff) < 0.05 else f"{diff:+.1f} points"
                    better = diff > 0
                elif abs(b) > 1e-9:
                    diff = (p - b) / abs(b) * 100
                    change = "no change" if abs(diff) < 0.05 else f"{diff:+.0f}%"
                    better = (diff < 0) == lower_is_better
                else:
                    diff, better = 0.0, True
                if change not in ("–", "no change") and key != "disruption_encounters":
                    change += " (better)" if better else " (worse)"
            table.append({"Metric": f"{label}{f' ({unit})' if unit else ''}", "Baseline": format_value(key, b), "Proposed": format_value(key, p), "Change": change})
        st.markdown(f"#### {title}")
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")

    metric = st.selectbox("Chart metric", list(METRICS), format_func=lambda k: METRICS[k][0], index=2)
    st.plotly_chart(charts.experiment_chart(rows, metric), width="stretch", key="chart_experiment", config=PLOT_CONFIG)
    with st.expander("How to read these results"):
        st.markdown(
            f"""
- **Baseline**: {CONFIGURATIONS['baseline'].split('(')[1].rstrip(')')}, no replanning. When its planned corridor closes, the robot waits for it to reopen.
- **Proposed**: priority score S = P + βW, route cost C(e) = D(e)(1 + αG(e)), replanning on blockage.
- Priority scheduling moves waiting time from High priority tasks to Low priority ones. It does not create capacity, so Low priority waiting time goes up.
- Congestion-aware routes are often longer in metres. The gain is in time, because congested corridors slow the robot.
- Averages of delivery time only include tasks completed within the horizon, so read them together with the completion rate.
- "Blockages encountered" counts the times a closed corridor affected a robot's route. The two configurations take different routes, so the counts differ.
- The same numbers can be reproduced from a terminal with `python -m backend.experiments --seeds 10`.
            """
        )


def render_data() -> None:
    database = get_db()
    counts = database.counts()
    st.markdown(
        f'<div class="card-sub">SQLite file: <code>{esc(database.path)}</code>. Current session id: {ss.session_id}. All records are simulated.</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns([1.4, 1.2, 1])
    table = c1.selectbox("Table", list(TABLES), format_func=lambda t: f"{t} ({counts[t]} rows)")
    scope = c2.radio("Scope", ["This session", "All sessions"], horizontal=True)
    rows = database.fetch(table, ss.session_id if scope == "This session" else None, limit=1000)
    frame = pd.DataFrame(rows)
    c3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    c3.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8"), file_name=f"roboclem_{table}.csv",
                       mime="text/csv", width="stretch", disabled=frame.empty)
    if frame.empty:
        st.markdown('<div class="empty">No rows yet for this selection.</div>', unsafe_allow_html=True)
    else:
        st.dataframe(frame, hide_index=True, width="stretch", height=420)
        st.caption("Newest rows first, up to 1000.")
    with st.expander("Delete stored data"):
        confirm = st.checkbox("I want to delete every row in Roboclem.db")
        if st.button("Delete all stored data", disabled=not confirm):
            if database.clear_all():
                ss.session_id = database.start_session("dashboard")
                ss.sim._recorder = database.recorder(ss.session_id)
                ss.pop("exp_rows", None)
                st.rerun()
            else:
                st.warning(database.storage_warning)


# -------------------------------------------------------------------- layout


def queue_summary_html(sim: Simulation) -> str:
    """Read-only queue content; safe to refresh inside a timed fragment."""
    pending = sim.scheduler.rank(sim.pending_tasks(), sim.clock)
    active = sim.active_tasks()
    done = sim.completed_tasks()
    chips = (
        f'<span class="chip amber">{len(pending)} pending</span>'
        f'<span class="chip cyan">{len(active)} active</span>'
        f'<span class="chip green">{len(done)} completed</span>'
    )
    rows = []
    for task in active[:2]:
        robot = next((r for r in sim.robots if r.task is task), None)
        stage = "to pickup" if task.status == "assigned" else "to destination"
        rows.append(
            f'<div class="task p{task.priority}">'
            f'<div class="task-head"><span>#{task.id} · {esc(task.item)}</span><span>{esc(task.priority_label)}</span></div>'
            f'<div class="task-meta">{esc(task.pickup)} → {esc(task.dropoff)} · {esc(robot.id) if robot else "—"} · {stage}</div>'
            f'</div>'
        )
    for scored in pending[:3]:
        task = scored.task
        rows.append(
            f'<div class="task p{task.priority}">'
            f'<div class="task-head"><span>#{task.id} · {esc(task.item)}</span><span>score {scored.score:.1f}</span></div>'
            f'<div class="task-meta">{esc(task.pickup)} → {esc(task.dropoff)} · waited {scored.waiting:.0f} s · {esc(task.priority_label)}</div>'
            f'</div>'
        )
    if not rows:
        rows.append('<div class="empty">Queue clear. Submit a request above.</div>')
    return f'<div class="rc-chips" style="margin-bottom:8px">{chips}</div>{"".join(rows)}'


def render_live_operations() -> None:
    """Live map, robot cards and read-only telemetry; never advances twice."""
    col_map, col_side = st.columns([1.65, 1], gap="medium")
    with col_map:
        with st.container(key="card_map"):
            st.markdown('<div class="card-title">Hospital map</div>', unsafe_allow_html=True)
            render_map()
    with col_side:
        with st.container(key="card_queue"):
            st.markdown('<div class="card-title">Live delivery queue</div>', unsafe_allow_html=True)
            st.markdown(queue_summary_html(ss.sim), unsafe_allow_html=True)
            st.caption("Open Full delivery queue below for cancellation controls and complete history.")


@st.fragment(run_every=SIM_REFRESH_SECONDS if ss.running else None)
def live_operations() -> None:
    """Single refresh boundary for the clock, KPIs, map and live queue."""
    try:
        advance_sim()
        render_metrics()
        render_live_operations()
    except Exception as exc:
        st.error(f"Live dashboard refresh failed without stopping the app ({type(exc).__name__}: {exc}).")

if not ss.running and (sim.pending_tasks() or sim.active_tasks()):
    st.info("The simulation is paused with deliveries outstanding. Switch on Run simulation in the sidebar to continue.")

tab_ops, tab_env, tab_log, tab_stats, tab_exp, tab_data = st.tabs(
    ["Operations", "Environment", "Activity log", "Analytics", "Experiments", "Data"],
    on_change="rerun",
    key="main_tabs",
)

with tab_ops:
    # Keep this fragment at the same position across tab changes. Removing a
    # scheduled fragment during a full rerun leaves orphaned timer callbacks.
    with st.container(key="card_request"):
        render_request_panel()
    live_operations()
    with st.expander("Full delivery queue and cancellation controls"):
        render_queue()

with tab_env:
    if ss.get("main_tabs") == "Environment":
        render_environment()

with tab_log:
    if ss.get("main_tabs") == "Activity log":
        render_log()

with tab_stats:
    if ss.get("main_tabs") == "Analytics":
        render_analytics()

with tab_exp:
    if ss.get("main_tabs") == "Experiments":
        render_experiments()

with tab_data:
    if ss.get("main_tabs") == "Data":
        render_data()
