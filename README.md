# Multi-Agent Parking & Solar Energy Simulation

A Python simulation of parking allocation, vehicle departures, and weather-aware energy decisions using **SPADE agents communicating over XMPP**. The repository contains three parking-node implementations, a Docker configuration for the Prosody messaging server, and scikit-learn training scripts.

![Python](https://img.shields.io/badge/Python-3D314A?style=flat-square&logo=python&logoColor=FFD9E2)
![Agents](https://img.shields.io/badge/SPADE_%2F_XMPP-8E5572?style=flat-square)
![ML](https://img.shields.io/badge/scikit--learn-B76E79?style=flat-square&logo=scikitlearn&logoColor=white)

**Status:** experimental simulation. Agent behaviors and training code are inspectable, but a clean three-node run is not independently verified. Federated aggregation is a placeholder, not an implemented feature.

## What the project explores

- Allocating parking spaces and queuing vehicles when capacity is exhausted.
- Requesting availability from other parking managers and proposing redirects.
- Simulated vehicle sessions, departures, and invoices in DH.
- Fetching Rabat weather from OpenWeatherMap for solar-production inputs.
- Predicting solar output from temperature and cloud cover with a random forest.
- Simulating buy/sell decisions against a fixed parking demand threshold.

This is a software simulation: it does not operate physical gates, chargers, solar panels, or an electricity-market connection. The agents use explicit behaviors and messages, not LLM reasoning.

## Agent architecture

```mermaid
flowchart TD
    V[Vehicle agents] -->|PARK_REQUEST| P[Parking manager]
    P -->|Accept, wait, redirect| V
    V -->|EXIT_REQUEST| X[Exit agent]
    X -->|Departure metadata| P
    P -->|INVOICE| V
    P <-->|Availability messages| O[Other parking managers]
    W[Weather agent] --> S[Solar agent]
    W --> E[Energy manager]
    S -->|Simulated solar production| E
    E -->|INITIAL_ENERGY| P
    E -->|Energy decision| G[Grid agent]
```

The main vehicle flow contacts the parking manager directly. Entry-gate and spot agents are also started, but their separate message protocols are not fully connected to that flow.

| Component | Implemented role |
| --- | --- |
| `VehicleAgent` | Random initial battery, service selection, parking request, simulated stay, exit and invoice states |
| `ParkingManagerAgent` | Capacity, queues, availability requests, redirect negotiation, and invoice calculation |
| `ExitAgent` | Forwards vehicle departure metadata to its parking manager |
| `WeatherAgent` | Fetches temperature and cloud cover for Rabat |
| `SolarAgent` | Calculates simulated production using a weather-dependent formula |
| `EnergyManagerAgent` | Loads a solar-output regressor and applies a demand-threshold decision |
| `ElectricityGridAgent` | Records simulated energy exchanges in an internal balance |
| `EntryGateAgent` / `SpotAgent` | Additional entry and spot behaviors, partially disconnected from the main flow |
| `FederatedServerAgent` | Placeholder setup message; no aggregation behavior and not started by `main.py` |

## Repository map

`P1/`, `P2/`, and `P3/` each contain a node entry point, agent sources, datasets, model artifacts, and a Prosody configuration. Representative files:

- [P1 entry point](P1/main.py)
- [Parking manager](P1/agents/parking_manager_agent.py) and [vehicle state logic](P1/agents/vehicle_agent.py)
- [Energy manager](P1/agents/energy_manager_agent.py) and [energy-training script](P1/train_energy_model.py)
- [Requirements](P1/requirements.txt) and [Prosody Compose file](P1/docker-compose.yml)
- [Archived console captures](P1/capture)

There is no `coordinator_agent.py` source in the inspected tree, despite compiled cache entries with that name. The entry points orchestrate agent startup.

## Setup for local evaluation

Use a disposable local environment. Python 3.11 is a reasonable starting point based on the committed bytecode, but the full dependency combination has not been validated. Requirements pin SPADE 3.3.3, NumPy 1.26.4, and pandas 2.0.3, with duplicate entries and other dependencies left unpinned.

```bash
git clone https://github.com/oumas3/parking_multi_agent.git
cd parking_multi_agent
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Then work from the node directory, because code uses relative data and model paths:

```bash
cd P1
python -m pip install -r requirements.txt
docker compose up -d
```

**Docker starts Prosody only.** It does not run Python agents. All three Compose files expose port 5222 and use the same container name, so do not start all three unchanged on one host.

### Accounts and configuration

Agent startup uses `auto_register=False`. Provision matching XMPP accounts on the `localhost` virtual host before launching. For example, the included server can be administered with:

```bash
docker exec -it prosody_latest prosodyctl adduser parking_manager_p1@localhost
```

Create the remaining P1 accounts used by [main.py](P1/main.py):

- `entry_gate_p1`, `energy_manager_p1`, `solar_p1`, `weather_p1`, `exit_agent_p1`, and `grid_p1` at `localhost`.
- `spot1` through `spot4` at `localhost`.
- `vehicle1_p1` through `vehicle10_p1` at `localhost`.

Each account's password must match its local agent configuration. Agent passwords and weather API keys are currently hard-coded: replace them with local configuration or environment-variable handling, and revoke any exposed active weather key. Setting environment variables alone will not change the current code.

The Prosody configuration does not require encrypted client connections; keep this setup local. The account-registration command and the full agent startup procedure have not been executed during this review.

Once configuration is ready, the P1 entry point is:

```bash
python main.py
```

It launches seven infrastructure agents, four spot agents, and ten vehicles, and then runs indefinitely. Vehicle stays are randomly selected between 90 and 150 seconds. Stop the process with Ctrl+C; graceful agent shutdown is not implemented. P2 and P3 have their own entry points, but the coordination issues below need resolution before claiming a successful three-node setup.

## Machine learning and verification

### Solar-output regression used by the energy manager

From `P1/`:

```bash
python train_energy_model.py
```

This script trains a `RandomForestRegressor` with 100 trees using `temperature` and `cloud_cover` to predict `solar_power`. It uses an 80/20 random split with seed 42 and writes `energy_regressor.pkl`, which the energy manager loads.

The script was successfully rerun on the committed **26-row P1 energy dataset** during a documentation review on **10 October 2026**. Its six-row test split printed **MSE 221.36** and **R² 0.92**. These are small-dataset smoke-check results, not evidence of real-world forecasting performance or system-level parking efficiency. The dataset's collection/generation provenance is not documented.

### Other training artifacts

| Script / artifact | Source-level finding |
| --- | --- |
| `ml/train_parking_model.py` | Random forest classifies an `action` label from occupancy, weather, and energy-state features; it is not an occupancy regressor |
| Parking classifier output | Training paths depend on the working directory; running from `P1/ml` writes to `P1/models`, while committed artifacts are under `P1/ml/models` |
| `ml/train_solar_ml.py` | References `data/solar_dataset.csv`, which is absent from the inspected tree |
| Extra `.pkl` files | Present, but their provenance and runtime use are not established by filenames |
| Federated learning | No model-update exchange, aggregation, or global-model evaluation is implemented in the server-agent source |

The parking classifier is not called in the inspected parking-manager code. Committed pickle artifacts were not loaded during this audit; the energy model was regenerated from the training script.

## Known coordination gaps

- **Peer configuration:** P3's `OTHER_PARKINGS` includes P3 itself and omits P1; its availability request metadata also identifies the sender as P2.
- **Redirect addressing:** managers send short labels such as `P2`, while vehicle code treats the destination as a message JID. Redirect handling can also send a duplicate parking request.
- **Queue bookkeeping:** exit handling appends a freed space to `free_spots` and then assigns it to a queued vehicle without removing it from that list.
- **Energy transfer:** managers send `ENERGY_REQUEST`, but no corresponding donation/transfer handler was found in the inspected sources.
- **Protocol separation:** manager behaviors are added without SPADE message templates. Type filters occur after receipt; distinct message routing should be made explicit and tested. See [SPADE agent communications](https://spade-mas.readthedocs.io/en/latest/spade.html).
- **Simulation consistency:** energy/power units, battery percentages, and billing calculations are mixed. Vehicle battery state is not updated through a charging process.
- **Timing and state:** several periodic behaviors use 6000-second intervals despite shorter comments; capacity changes are in memory rather than continuously persisted.

## Focused next steps

1. Move credentials into configuration and rotate any active exposed API key.
2. Parameterize node IDs, peer JIDs, and capacity paths instead of maintaining three copied agent stacks.
3. Correct redirect and queue invariants, then test a two-parking overflow scenario.
4. Make energy-transfer messages and units consistent; separate implemented behavior from planned ML extensions.
5. Add a reproducible environment, provisioning instructions, and automated simulation checks before advertising deployment readiness.

**Acceptance target:** each vehicle occupies at most one space; occupied and free spaces never overlap; redirection reaches a valid peer JID; an exit frees exactly one space and generates one invoice. These are proposed checks, not passing test claims.

## Attribution and reuse

This repository is maintained at [oumas3/parking_multi_agent](https://github.com/oumas3/parking_multi_agent). The inspected materials do not establish individual or collaborator responsibilities, a publication, or a named funded research initiative, so none are inferred here.

No license file was found. This documentation does not select or grant a new license.
