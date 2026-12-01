# ROBOCLEM — Hospital Delivery Robot Simulator

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit 1.67+](https://img.shields.io/badge/Streamlit-1.67%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NetworkX](https://img.shields.io/badge/NetworkX-graph%20routing-4A7C59)](https://networkx.org/)

ROBOCLEM is a browser-based simulator for studying hospital delivery-robot operations. An operator requests a delivery, the system validates it, assigns a robot, plans a route and records the mission from pickup through handover. Corridor congestion and closures can be changed while the simulation runs.

I created this project as a way to practise what I have been learning. It is not connected to a physical robot and has not been validated for clinical or safety-critical use.

## Contents

- [Highlights](#highlights)
- [Key tools and technologies](#key-tools-and-technologies)
- [Robotics and mechatronics concepts](#robotics-and-mechatronics-concepts)
- [Requirements](#requirements)
- [Installation and launch](#installation-and-launch)
- [Using the dashboard](#using-the-dashboard)
- [Optional Gemini integration](#optional-gemini-integration)
- [Scheduling and route models](#scheduling-and-route-models)
- [Tests and experiments](#tests-and-experiments)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [Author](#author)
- [License](#license)

## Highlights

- Natural-language requests through Gemini tool calling or a built-in offline parser.
- An eight-department, fourteen-corridor hospital graph with editable environment settings.
- Priority scheduling compared with a first-in, first-out baseline.
- Dijkstra routing using corridor length and congestion.
- Route checks and recovery when a corridor is closed.
- A fleet of one to three robots sharing a task queue.
- One-robot-per-corridor reservations, with FIFO turn-taking for waiting robots.
- A first-order battery budget, reserve checks and dock charging.
- Live robot telemetry, an activity log, session metrics, SQLite storage and seeded experiments.

## Key tools and technologies

| Tool or technology | Role in the project |
| --- | --- |
| **Python** | Implements the simulator, scheduling policies, route logic, data handling and experiments. |
| **Streamlit** | Builds the interactive dashboard and manages browser-session controls. |
| **NetworkX** | Represents the hospital as a graph and supports weighted route planning. |
| **Plotly** | Produces analytics and experiment charts. |
| **Pandas** | Organizes tabular results for dashboard views and analysis. |
| **Google GenAI SDK (Gemini)** | Provides optional natural-language interpretation and tool calling. The app has a default offline parser. |
| **SQLite** | Stores delivery sessions, activity, robot movements, routes, disruptions, replans and experiment results. |
| **pytest** | Runs the automated regression and dashboard tests. |

## Robotics and other design concepts

| Concept | Representation in ROBOCLEM |
| --- | --- |
| Mission state machine | Robots move through standby, pickup travel, loading, delivery travel, unloading, return, waiting and charging states. |
| Graph navigation | Departments are nodes; corridors are weighted, undirected edges. |
| Route optimization | Dijkstra's algorithm selects an open route by distance and congestion cost. |
| Task scheduling | Priority is balanced against time spent waiting. FIFO is available as a baseline. |
| Dynamic environment | Corridors can be blocked or reopened during operation during which the proposed configuration can replan. |
| Fleet coordination | Corridors have single capacity and queued robots take turns entering them. |
| Energy management | A simple Wh-per-metre energy model budgets the the robots planned mission, service draws, return to dock and reserve. |
| Experiment design | Seeded workloads support repeatable comparisons between scheduling and routing policies. |
| Telemetry | Task events, routes, movement, disruptions and replans can be reviewed and stored. |

## Requirements

- Python 3.10 or newer, Python 3.11 is recommended.
- Git for cloning and contributing.
- Internet access for package installation and optional Gemini requests.

The dashboard can be used without a Gemini key.

## Installation and launch

Clone or download the repository, then open a terminal in its root directory (the folder containing `app.py` and `requirements.txt`):

```bash
python -m venv .venv
```

Activate the virtual environment and install the dependencies:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

Streamlit prints the local address, usually <http://localhost:8501>.

## Using the dashboard

Try one of these requests in the Operations panel:

```text
1. Take urgent medicine from Pharmacy to ICU
2. Bring dressings from Medical Storage to Emergency Department
3. The ER needs blood results from the lab immediately
```

`ER` resolves to Emergency Department, `lab` resolves to Laboratory. The live map shows robots and their remaining routes. Use the Environment controls to change congestion or close a corridor, then observe the route and activity log. To run a fleet, select the robot count, press **Reset** and submit several requests.

## Optional Gemini integration

The app looks for a key in this order: the session key entered in the sidebar, Streamlit secrets, then `GEMINI_API_KEY` or `GOOGLE_API_KEY` in the environment or a local `.env` file.

Example `.env` entry:

```dotenv
GEMINI_API_KEY=your-key-here
```

The configured default model is `gemini-3.5-flash-lite`. Gemini can propose delivery or corridor actions through validated tools and then the app applies accepted actions. If Gemini is unavailable, the offline parser handles common phrasings. API access depends on the key, project permissions, quota and network. Do not commit API keys or Streamlit secrets.

## Scheduling and route models

### Task scheduling

The Proposed policy ranks pending work by:

```text
S = P + beta * W
```

`P` is priority (High = 3, Medium = 2, Low = 1); `W` is waiting time in seconds. With the default `beta = 0.01`, a task gains one score point for every 100 seconds it waits. The Baseline policy uses FIFO and ignores priority.

### Route planning

For each open corridor `e`, the route planner uses:

```text
C(e) = D(e) * (1 + alpha * G(e))
```

`D(e)` is distance in metres and `G(e)` is congestion from 0 to 1. Blocked corridors are excluded. `alpha = 0` gives distance-only routing. Congestion influences route choice, but the robot's physical speed remains constant.

Each new delivery request randomizes the shared traffic snapshot. Between one and four open corridors receive heavy congestion (60–95%) whiles other corridors receive lower background values (2–35%). Department coordinates are used to draw the map and do not have to match corridor distances.

### Battery and corridor rules

The default battery model uses 500 Wh capacity, 1 Wh per metre of movement, 2 Wh per loading or unloading operation, a 15% return reserve, a 30% low-battery threshold and linear charging at 12.5 Wh/s. These are illustrative parameters, not hardware measurements. Before dispatch, the simulator checks the planned pickup, delivery and return routes, service draws and reserve.

A corridor is an undirected, single-capacity resource. A robot that finds it occupied waits at its department. Robots tha are waiting take turns in FIFO order. Junction conflict handling and physical collision avoidance are not implemented in this project.

## Tests and experiments

Run the test suite from the repository root:

```bash
python -m pytest -q
```

Check Python syntax and bytecode compilation:

```bash
python -m compileall -q app.py backend tests
```

Compare the Baseline and Proposed configurations over seeded scenarios:

```bash
python -m backend.experiments --seeds 10
```

The experiment runner covers normal operation, corridor disruptions and competing requests. It reports averages over the requested seeds. Results vary by scenario and metric, the Proposed policy is not expected to outperform the Baseline on every measure.

## Architecture

```mermaid
flowchart TD
    Operator[Operator request] --> UI[Streamlit dashboard: app.py]
    UI --> Agent[Gemini tools or offline parser]
    Agent -->|validated proposed action| UI
    UI --> Sim[Simulation state machine]
    Sim --> Scheduler[Task scheduler]
    Sim --> Graph[Hospital graph and route planner]
    Sim --> LiveMap[Live-map snapshot]
    LiveMap --> SVG[Browser-rendered SVG map]
    Sim --> Recorder[Recorder callback]
    Recorder --> DB[(SQLite database)]
    Sim --> Experiments[Seeded evaluation runs]
```

`app.py` is the entry point and connects the interface to the backend. `robot_simulator.py` owns mission decisions and movement. The map receives read-only snapshots, it does not make planning decisions. The experiment runner uses the same simulator classes as the dashboard.

## Project structure

```text
.
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── backend/
│   ├── agent.py
│   ├── charts.py
│   ├── database.py
│   ├── experiments.py
│   ├── hospital_graph.py
│   ├── live_map.py
│   ├── robot_map.py
│   ├── robot_simulator.py
│   ├── scheduler.py
│   └── frontend/smooth_map/index.html
└── tests/
    ├── test_battery_corridors.py
    ├── test_core.py
    ├── test_patch.py
    └── test_resilience.py
```

## Limitations

- The hospital layout and workloads are fictional. The results do not have clinical evidence.
- There is no localization, sensing, SLAM, motor control, acceleration, braking-distance model, robot geometry or pedestrian simulation.
- Corridor blockages are graph flags, not sensor-detected obstacles. Corridor reservations do not handle junction conflicts or provide physical collision avoidance.
- The battery model is a first-order energy account. It omits payload, battery ageing, temperature, voltage curves and validated prediction. An unexpected detour may use more energy than planned.
- Congestion changes route cost,but not travel speed.
- Local SQLite storage is for development and demonstration, not durable production hosting.

## Contributions

Issues and pull requests are welcome. Please describe the behavior being changed and include the tests or checks run with the change. Keep credentials and generated databases out of commits.

## Author

**Clement Asare**

- GitHub: [@clementasare](https://github.com/clementasare)
- LinkedIn: [Clement Asare](https://www.linkedin.com/in/c-asare)
- Portfolio: [clementasare.github.io](https://clementasare.github.io/)

