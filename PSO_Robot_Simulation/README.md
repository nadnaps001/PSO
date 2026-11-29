# PSO Robot Navigator

A classroom-ready, static 2D robot path-planning simulation in **Python + NumPy + Pygame**.
One particle represents one complete waypoint route. PSO searches for a short,
collision-free route with fewer sharp turns; a separate animation follows the validated route.

![Seed 7 with the dashed first safe route and the shorter validated route](preview.png)

## Quick run

Use **Python 3.12** and open a terminal in this folder (the one containing
`simulator.py`). The live simulator needs a desktop display.

**Windows / PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe simulator.py
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python simulator.py
```

Press **Space** to start or pause the search, then **D** to drive the validated
route. Press **E** to export results to `outputs/`, or **Esc** to quit. Add
`--autoplay` to the simulator command to search and drive automatically.
The commands use the virtual environment directly, so activation is unnecessary.
In VS Code, select its Python executable as the interpreter.

## Give the live demonstration

1. Open the simulator. Point out the messy candidate routes and the unsafe orange best route.
2. Press **N** twice to advance exactly one PSO iteration each time. Explain that all waypoint coordinates update together.
3. Press **Space** to resume. The default 350-iteration search takes about 10 seconds at the displayed 35 iterations per second.
4. Pause midway. The convergence chart marks the first safe iteration. Click **Last 50** or press **Z** to inspect recent fitness changes on a linear scale.
5. Resume until **Route validated** appears. Press **F** to toggle the dashed first safe route over the solid final route. On seed 7, the first safe route measures 183.63 units at iteration 5. The final route measures 113.60 units, a 38.1% reduction.
6. Click **Drive robot** or press **D**. The bright trail shows where the robot has traveled. The sidebar counts down the distance along the remaining route. The default drive takes about 9.5 seconds.
7. Click **Next seed** or press **G** and repeat. Discuss why the result can change.
8. Press **E** to export the current best route and convergence history.

To run both stages automatically:

```bash
python simulator.py --autoplay
```

In this README, `python` means your selected virtual-environment interpreter.
You can always substitute its full path from the setup commands.

| Action | Key / button |
|---|---|
| Start search; pause/resume search or robot | Space / primary button |
| Advance one iteration and pause | N |
| Execute validated route; replay after arrival | D / Drive robot |
| Reset with the same seed | R / Reset same seed |
| Reset with the next seed | G / Next seed |
| Show/hide current swarm routes | S |
| Show/hide straight-line baseline | B |
| Show/hide the first safe route once found | F / map overlay button |
| Switch convergence between the full run and the last 50 iterations | Z / Full run / Last 50 |
| Search at 15 / 35 / 90 iterations per second | 1 / 2 / 3 |
| Export JSON and CSV | E |
| Quit | Escape |

The full-run chart uses `log(1 + fitness)` for vertical spacing. The recent view
uses the fitness range over the latest 50 steps. Both label the axis in original
fitness values. A flat line means the best score held steady over the displayed steps.

Changing display speed changes presentation pacing, not the PSO equations or
result for a fixed seed. The window can be resized; its layout retains its aspect ratio.

## Small project structure

| File | Purpose |
|---|---|
| `planner.py` | Geometry, objective, PSO update, waypoint decoding, robot interpolation |
| `simulator.py` | Pygame drawing, controls, incremental search, robot animation, export |
| `checks.py` | Geometry, optimizer, playback, and interface checks |
| `experiments.py` | Optional multi-seed parameter comparisons and Sphere/Rastrigin checks |
| [Theory.md](Theory.md) | Concepts from scratch, equation example, code reading order, presentation notes |
| `VALIDATION.md` | Measured results and the scope of the checks |
| `requirements.txt` | Two tested dependencies |
| `example_output/` | Default route JSON and convergence CSV |
| `validation/experiments.csv` | All measured parameter-run results |

The live app requires only the first two Python files. There is no PSO library
hidden underneath: the update equation is implemented directly in NumPy.
The convergence graph is drawn in Pygame, so Matplotlib is unnecessary.

## How the logic fits together

**Encoding.** Five intermediate waypoints produce a ten-dimensional particle:

```text
[x1, y1, x2, y2, x3, y3, x4, y4, x5, y5]
```

The start and goal are fixed and are added when the route is decoded. With
48 particles, the position matrix has shape `(48, 10)`. A decoded batch has
shape `(48, 7, 2)`: start, five waypoints, goal.

**Initialization.** Half the population is sampled over the whole map. Half is
sampled by randomly perturbing the straight route. Both groups are random;
neither receives a precomputed safe path. Some candidates can already be safe
at iteration zero for other seeds. Unsafe search candidates are allowed because
they are hypotheses, not physical robot movements.

**Evaluation.** For each candidate, compute distance, bending, and exact
segment-obstacle collisions. The objective minimized is

\[
J = D + \lambda_s S + \lambda_c(H+Q).
\]

- `D`: sum of segment lengths, in arbitrary world units.
- `S`: sum of `1 - cos(turn angle)` over intermediate waypoints.
- `H`: number of unsafe segment-obstacle pairs; an out-of-bounds route also adds one hit.
- `Q`: sum of squared normalized penetration into inflated obstacles.
- `lambda_s = 0.8`: default bending weight.
- `lambda_c`: at least 1000, and increased automatically if the feasible-score bound requires it.

The graded penetration term gives the optimizer information about how deeply
a route crosses an obstacle. The large hit penalty separates safe and unsafe routes.

For the bounded waypoint representation, every feasible route has

\[
D \le (K+1)\lVert upper-lower\rVert_2,\qquad S \le 2K.
\]

The collision weight exceeds the corresponding maximum feasible score. Thus
**any safe route scores better than every unsafe route** in this representation,
even if you increase the smoothness weight. This does not guarantee PSO finds
a safe route; it guarantees the objective ranks safety correctly.

**Collision geometry.** An obstacle with radius `R` is expanded to

\[
R_{effective} = R + r_{robot} + margin.
\]

The robot radius is 1.4 units and required body clearance is 1.1 units. The
orange halo shows the region the robot center must avoid. For every entire
line segment, project the obstacle center onto that segment and compute the
closest distance. A tangent to an inflated obstacle is rejected, with a small
numerical tolerance. Testing only waypoint coordinates would miss collisions
between waypoints.

The map boundaries are shrunk by the robot radius and margin as well. The
rectangle is convex, so a segment whose endpoints are inside these bounds
stays inside them.

**PSO update.** Generate separate random values for each particle coordinate.
Compute inertia, personal attraction, and global attraction; clamp extreme
velocities; move the waypoints; clip them to bounds with a damped velocity bounce.
Evaluate the new paths and update personal and global best memories using copies.
Inertia decreases linearly from 0.85 to 0.35 across the iteration budget.

**Execution.** When search finishes, independently validate the best route.
Only a safe route enables **Drive robot**. A frozen copy of that route is
followed at 12 world units per second using arc-length interpolation. The
robot arrives exactly at the goal. Its physical motion and the optimizer's
waypoint velocities are separate quantities.

## Read the code in this order

1. `Settings`: the parameter names and defaults.
2. `World.routes`: decode one flat particle into a complete route.
3. `World.metrics`: distance, bend cost, analytic collision checks, and fitness.
4. `Swarm.__init__`: position, velocity, personal best, global best.
5. `Swarm.step`: the PSO equation and memory updates.
6. `PathPlanner`: connect the general optimizer to this objective.
7. `point_along_route`: separate constant-speed robot execution.
8. `Simulator.update`: advance search or drive without blocking the event loop.
9. Drawing and controls in `simulator.py`.

## Parameter experiments

Keep the seed fixed when illustrating one parameter change:

```bash
python simulator.py --seed 7 --w-start 0.9 --w-end 0.9
python simulator.py --seed 7 --w-start 0.35 --w-end 0.35
python simulator.py --seed 7 --c1 2.2 --c2 1.2
python simulator.py --seed 7 --c1 1.2 --c2 2.2
python simulator.py --seed 7 --smoothness 0
```

Then compare multiple seeds rather than selecting one flattering run:

```bash
python experiments.py --seeds 20 --output outputs/experiments.csv
```

The script compares six parameter settings and prints successful-route distance
mean and population standard deviation. Failures remain in the CSV. It also
runs the same `Swarm` class on Sphere and Rastrigin. Changing the objective is
the main difference between these mathematical examples and robot navigation.

When smoothness weight differs, compare distance and smoothness separately;
the combined fitness values belong to different objectives. There is no claim
that one setting is universally best. This comparison uses one map and the
same particle/iteration budget, not a broad robotics benchmark.

## Exports and noninteractive execution

Pressing **E** writes `outputs/route.json` and `outputs/convergence.csv`.
The JSON includes geometry, settings, route, metrics, safety flag, and whether
optimization finished. Its `first_safe` field records the route, iteration, and
distance of the first collision-free best. It contains `null` until one is found.
Exporting midway records an unfinished run.

```bash
python simulator.py --headless --export outputs
python simulator.py --headless --snapshot final.png --export outputs
python checks.py
```

Headless mode exits with status 2 if search ends with an unsafe route. A
failure is reported as **No safe route found** in the live interface; the robot
stays at the start. Try a different seed, more particles/iterations, or a less
restrictive representation. That message does not prove that no feasible path exists.

## What this first version demonstrates

This is geometric planning in a fully known, static environment. The robot is
modeled as a disc and follows a piecewise-linear route with ideal tracking.
The turn penalty discourages sharp bends but does not produce a continuously
curved trajectory or impose steering, acceleration, or minimum-turn-radius constraints.

PSO finds a best-known route, not a certified globally shortest route. A fixed
number of waypoints limits which routes can be represented. More waypoints
increase flexibility and also increase optimization difficulty.

There are no sensors, SLAM, localization errors, moving obstacles, or physical
hardware controller in this version. It is a useful application demonstration
and a foundation for later work on those topics. A* or a visibility-graph planner
would be sensible comparison baselines if evaluating shortest-path performance.

For later replanning, freeze the robot at its current position, introduce the
changed obstacle, make the current robot position the new start, and run a new
search with fresh or re-evaluated memories. Old `pbest` and `gbest` scores cannot
be trusted after the objective changes. Do not move again until the new route
is validated.

## Sources

- Kennedy and Eberhart, *Particle swarm optimization*, ICNN 1995,
  [DOI: 10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968).
- [Nav2 inflation documentation](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_plugins/inflation/):
  a practical reference for robot-footprint-aware obstacle margins. This demo
  implements analytic circle inflation, not Nav2's grid costmap.
- [NumPy Generator documentation](https://numpy.org/doc/stable/reference/random/generator.html):
  seeded random generation. Use the pinned versions for repeatability.
- [Pygame documentation](https://www.pygame.org/docs/): display, drawing, events, fonts, and time.

The chosen objective, initialization mixture, parameter values, and interface
are design choices for this educational project, not claims that the cited
sources recommend exactly this implementation.
