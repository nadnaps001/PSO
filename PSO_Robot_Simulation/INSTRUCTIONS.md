# PSO Robot Navigator instructions

Use this simulator to watch particle swarm optimization search for a robot
route, compare it with the first safe route, and drive the robot to the goal.

## Quick run on this Windows computer

Open PowerShell or the VS Code terminal and run these commands.

```powershell
cd "C:\Users\Admin\Projects\PSO\PSO_Robot_Simulation"
.\.venv\Scripts\python.exe simulator.py
```

Press **Space** to begin searching. When **Route validated** appears, press
**D** to drive the robot. Press **Esc** to close the window.

The following Windows commands assume the terminal is in the folder containing
`simulator.py`. The live simulator needs a desktop display.

## First-time setup

Run this setup when preparing a fresh copy of the project. The existing workspace
already has a virtual environment. The project has been checked with Python
3.12 and Python 3.14.5.

### Windows / PowerShell

From the repository root, enter the simulator folder, create the environment,
and install the dependencies.

```powershell
cd PSO_Robot_Simulation
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe simulator.py
```

`py` selects the default installed Python. To choose Python 3.12 explicitly,
use `py -3.12 -m venv .venv` for the environment creation command.

### macOS / Linux

From the repository root, use an installed Python 3.12 interpreter.

```bash
cd PSO_Robot_Simulation
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python simulator.py
```

For the Windows examples below, replace `.\.venv\Scripts\python.exe` with
`.venv/bin/python` on macOS or Linux. Both forms run the virtual environment
directly, so activation is unnecessary.

## Give a demonstration

1. Launch the simulator. With default seed 7, the orange best candidate crosses
   an obstacle and the background lines show the swarm's candidate routes.
2. Press **N** to advance one iteration at a time, or **Space** to search
   continuously. Press **Space** again to pause or resume.
3. Once a safe route is found, its first version appears as a dashed purple
   overlay. Press **F** or click the overlay button to hide or show it.
4. Click **Last 50** or press **Z** to inspect recent fitness improvements.
   **Full run** shows the complete search. The chart marks the first safe iteration
   whenever it is inside the displayed range.
5. Wait for **Route validated**. For default seed 7, the first safe route is
   about 183.63 units long at iteration 5. The final route is about 113.60 units,
   a 38.1% reduction in length.
6. Press **D** or click **Drive robot**. The bright mint trail shows the distance
   traveled, and the dim route shows what remains. The sidebar displays remaining
   distance along the route and percentage complete.
7. At **Goal reached**, press **D** to replay. Press **R** to repeat the search
   with the same seed, or **G** to reset with the next seed.
8. Press **E** to save the route and convergence history. Press **Esc** to quit.

## Keyboard and mouse controls

| Action | Key | Button |
|---|---|---|
| Start search, then pause or resume search or driving | Space | Start search / Pause / Resume |
| Advance one search iteration and pause | N | Keyboard control |
| Drive a validated route or replay after arrival | D | Drive robot / Replay robot |
| Reset using the same seed | R | Reset same seed |
| Reset using the next seed | G | Next seed |
| Toggle candidate swarm routes during search | S | Keyboard control |
| Toggle the straight-line baseline | B | Keyboard control |
| Toggle the first safe route once found | F | Show first safe / Hide first safe |
| Switch chart range during search or after validation | Z | Full run / Last 50 |
| Search at 15 / 35 / 90 iterations per second | 1 / 2 / 3 | Keyboard control |
| Save JSON and CSV results | E | Keyboard control |
| Close the simulator | Esc | Window close button |

The full-run chart uses a logarithmic scale. **Last 50** uses a linear scale
over the most recent 50 steps. Both label the vertical axis with fitness values.
Search speed controls the presentation pace. Robot driving uses 12 world units
per second.

## Useful commands

Run each example separately from the simulator folder. Close the current live
window before launching another example from the same terminal.

### Search and drive automatically

```powershell
.\.venv\Scripts\python.exe simulator.py --autoplay
```

The window stays open after arrival so you can inspect the result or replay.

### Choose a seed or a larger search

```powershell
.\.venv\Scripts\python.exe simulator.py --seed 9
.\.venv\Scripts\python.exe simulator.py --seed 1 --waypoints 7
.\.venv\Scripts\python.exe simulator.py --seed 7 --particles 96 --iterations 600
```

### Change optimization parameters

```powershell
.\.venv\Scripts\python.exe simulator.py --seed 7 --w-start 0.9 --w-end 0.9
.\.venv\Scripts\python.exe simulator.py --seed 7 --c1 2.2 --c2 1.2
.\.venv\Scripts\python.exe simulator.py --seed 7 --smoothness 0
```

Use the same seed to compare individual parameter changes. Compare route length
and turn measure separately when changing the smoothness weight.

### Run without a window and export results

```powershell
.\.venv\Scripts\python.exe simulator.py --headless --export outputs
```

This completes the search, prints the final metrics, writes the result files,
and exits. Exit code 0 means the route passed the safety check. Exit code 2
means the search finished with an unsafe route.

### Save an interface screenshot as well

```powershell
.\.venv\Scripts\python.exe simulator.py --headless --export outputs --snapshot outputs/final.png
```

Use `--snapshot` together with `--headless` to save the final search interface.

### Save a run in its own folder

```powershell
.\.venv\Scripts\python.exe simulator.py --seed 9 --headless --export outputs/seed-9 --snapshot outputs/seed-9/final.png
```

For a live run, `--export` chooses where **E** saves the files.

```powershell
.\.venv\Scripts\python.exe simulator.py --seed 9 --export outputs/seed-9
```

### Run the automated checks

```powershell
.\.venv\Scripts\python.exe checks.py
```

The checks run with a headless display and report `OK` when they pass.

### Compare parameter settings across multiple seeds

```powershell
.\.venv\Scripts\python.exe experiments.py --seeds 20 --output outputs/experiments.csv
```

This runs seeds 0 through 19 for each of six parameter settings, saves 120 rows
to CSV, and prints feasibility and route-length summaries. It also runs the
optimizer on Sphere and Rastrigin functions.

### Show available command-line options

```powershell
.\.venv\Scripts\python.exe simulator.py --help
.\.venv\Scripts\python.exe experiments.py --help
```

## Simulator options

| Option | Default | Meaning |
|---|---|---|
| `--seed` | `7` | Nonnegative integer controlling random initialization |
| `--particles` | `48` | Number of candidate routes, at least 2 |
| `--waypoints` | `5` | Intermediate points per route, at least 1 |
| `--iterations` | `350` | Search iteration budget, at least 1 |
| `--w-start` | `0.85` | Starting inertia weight |
| `--w-end` | `0.35` | Ending inertia weight |
| `--c1` | `1.7` | Attraction toward each particle's personal best |
| `--c2` | `1.7` | Attraction toward the swarm's global best |
| `--smoothness` | `0.8` | Penalty weight for turns |
| `--export` | `outputs` | Destination directory for JSON and CSV files |
| `--autoplay` | Off | Start searching and drive after successful validation |
| `--headless` | Off | Finish the search and export without a live window |
| `--snapshot` | Unset | PNG destination for the final interface in headless mode |

Weights must be finite and nonnegative.

## Read the exported files

Paths are relative to the terminal's current folder. Exports create the
destination folder automatically and replace files with the same names.
Choose a different `--export` folder to keep separate runs.

| File | Contents |
|---|---|
| `outputs/route.json` | Settings, map geometry, final best route, metrics, safety result, and first safe route |
| `outputs/convergence.csv` | Best fitness at each iteration, including iteration 0 |
| `outputs/final.png` | Interface screenshot when requested with `--snapshot` |
| `outputs/experiments.csv` | Per-run parameter comparison results from `experiments.py` |

Exporting while searching saves the current best and sets
`optimization_finished` to `false`. The JSON's `first_safe` field contains
`null` until a safe route has been found.

## Resolve common startup problems

- If the terminal cannot find `simulator.py`, change into `PSO_Robot_Simulation`.
- If `.venv\Scripts\python.exe` is missing, follow the first-time setup commands.
- If an import reports missing `numpy` or `pygame`, install dependencies with
  `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- If `py` is unavailable, install Python or use an available `python` command
  to create the environment with `python -m venv .venv`.
- If the interface says **Ready to optimize**, press **Space** to start.
- If **Drive robot** is disabled, finish the search and wait for **Route validated**.
- If the search ends with **No safe route found**, press **G** for the next seed
  or launch with a larger particle count or iteration budget.
- For a terminal session without a desktop display, use `--headless`.

For the equations and a code walkthrough, read [Theory.md](Theory.md).
Measured results and check coverage are in [VALIDATION.md](VALIDATION.md).
