# Validation results

The stored parameter experiments and mathematical benchmarks were measured on
4 October 2026 with Python 3.12.14 and NumPy 2.3.5.

## Automated checks

On 29 November 2026, `python checks.py` passed **22 checks** on Windows with
Python 3.14.5, NumPy 2.3.5, pygame-ce 2.5.8, and SDL's dummy display.

The checks cover segment collisions with safe endpoints, tangent rejection,
robot radius and margin, endpoint projection, zero-length segments, batch
evaluation, wall bounds, invalid geometry, bend measurement, seed repeatability,
monotonic global-best score, velocity/iteration limits, penalty dominance under
large smoothness weights, Sphere convergence, robot interpolation, 1,000 robot
clearance samples, pause/single-step/drive/replay/reset, resized rendering,
exports, and refusal to animate an unsafe route. They also cover a first safe
route at initialization, one found during search, and a run that ends without
one. The interface checks exercise the overlay and chart controls, both trail
colors, and arrival and replay with seed 1 and seven intermediate waypoints.

## Default demonstration

| Quantity | Measured value |
|---|---:|
| Seed | 7 |
| Particles / intermediate waypoints / iterations | 48 / 5 / 350 |
| Initial best fitness | 1,607.78 (unsafe) |
| First safe route | Iteration 5, length 183.629576 world units |
| Final best fitness | 113.840618 |
| Final path length | 113.604907 world units |
| Final turn measure | 0.294639 |
| Collision penalty / unsafe hits | 0 / 0 |
| Minimum robot-body clearance | 1.100004 world units |
| Straight-line distance | 103.227903 world units (blocked by obstacles) |

The straight-line distance is a lower bound, not a feasible route or a certified
optimal safe route. The raw default output is in `example_output/`.

## Multiple seeds and parameter settings

`python experiments.py --seeds 20 --output validation/experiments.csv` evaluated
seeds 0--19 for each setting. All runs used 48 particles, 5 waypoints, and 350
iterations on the same map. Standard deviations below use population SD.

| Setting | Safe runs | Path length, mean +/- SD |
|---|---:|---:|
| Default: inertia 0.85 to 0.35, c1=c2=1.7 | 20/20 | 114.40 +/- 7.37 |
| Constant inertia 0.90 | 20/20 | 117.51 +/- 7.21 |
| Constant inertia 0.35 | 20/20 | 115.49 +/- 7.52 |
| Personal emphasis: c1=2.2, c2=1.2 | 20/20 | 112.29 +/- 5.87 |
| Social emphasis: c1=1.2, c2=2.2 | 20/20 | 117.43 +/- 8.43 |
| Smoothness weight zero | 20/20 | 114.08 +/- 6.84 |

Mean optimizer time was approximately 0.086--0.088 seconds per run in this
environment. Live animation deliberately paces the search to make it visible.
These results demonstrate repeatable feasibility on this particular map.
They do not establish a universal parameter ranking, global optimality, or
guaranteed success on other maps.

## Mathematical sanity checks

Using the same optimizer, seed 7, and 350 iterations:

- Sphere: best fitness approximately 7.34e-54.
- Rastrigin: best fitness reported as 0.0 at approximately
  `(7.82e-10, -3.67e-9)`; zero is due to floating-point rounding near the minimum.

Both objectives have a known minimum of zero at `(0,0)`. These are numerical
sanity checks, not a global-convergence proof.
