# Understand PSO and explain the robot project

## 1. Optimization from scratch

An optimization problem has **choices**, a **score**, and sometimes **constraints**.
For example, a robot route is a choice, its length is a score to minimize, and
avoiding obstacles is a constraint. The set of choices is the search space.
An optimum is a best feasible choice under the stated objective.

Obstacles make this difficult: moving one waypoint can shorten a route while
creating a collision elsewhere. There can be several passages around the
same obstacles. A locally good route may belong to an inferior passage.
The problem also has multiple continuous coordinates, rather than one scalar choice.

A **local minimum** is better than its nearby alternatives. A **global minimum**
is best across the whole feasible search space. A heuristic such as PSO seeks
good solutions without generally proving global optimality.

## 2. The swarm analogy

Imagine a group searching for a good feeding location. Each member has a
current location, momentum, a memory of its best location, and information
about the best location the group has found.

PSO turns those ideas into a numerical search rule. The analogy motivates the
algorithm; its mathematical behavior depends on the objective and update rules.

| PSO term | Mathematical function example | Robot route example |
|---|---|---|
| Particle position `x_i` | Coordinates of a candidate point | All intermediate waypoint coordinates of a route |
| Velocity `v_i` | How much those coordinates change | How much each waypoint coordinate changes |
| Fitness | Function value at the point | Distance + bend cost + collision cost |
| `pbest_i` | Best point found by this particle | Best route found by this particle |
| `gbest` | Best point found by the swarm | Best route found by any particle |

The visible routes are the swarm's hypotheses. They are not paths traveled
by 48 robots. The physical robot moves only in the second stage.

## 3. The equations

For particle `i`,

\[
v_i^{t+1}=w_t v_i^t+c_1r_1\odot(pbest_i-x_i^t)+c_2r_2\odot(gbest-x_i^t)
\]

\[
x_i^{t+1}=x_i^t+v_i^{t+1}.
\]

Here `r1` and `r2` are independent random vectors in `[0,1)` with one value for
each coordinate. The symbol `odot` means element-by-element multiplication.
For a ten-coordinate route, every term is a ten-coordinate vector.

**Momentum + memory + cooperation**:

- `w*v`: carry some of the previous movement forward.
- `c1*r1*(pbest-x)`: pull toward the particle's own best experience.
- `c2*r2*(gbest-x)`: pull toward the swarm's best experience.

The position update uses the **new** velocity. In the code, velocity clipping
and boundary handling modify these basic updates when needed.

### One numerical step

Use a one-dimensional particle with `x=2`, `v=0.5`, `pbest=1`, `gbest=0`,
`w=0.7`, `c1=c2=1.5`, `r1=0.4`, and `r2=0.6`.

\[
v_{new}=0.7(0.5)+1.5(0.4)(1-2)+1.5(0.6)(0-2)
=0.35-0.60-1.80=-2.05.
\]

\[
x_{new}=2-2.05=-0.05.
\]

This is an unconstrained equation example. A robot run also clips velocity
and handles coordinate bounds. Moving toward a remembered solution does not
guarantee improvement on every step: overshoot and random terms are possible.

## 4. Exploration and exploitation

**Exploration** investigates different regions and possible passages.
**Exploitation** refines routes near good candidates already found.

Higher inertia tends to retain larger movements; lower inertia damps them.
Higher cognitive weight strengthens attraction to personal experience; higher
social weight strengthens attraction to the common best solution. These are
tendencies, not universal guarantees: all terms interact with random values,
the objective landscape, bounds, and velocity limits.

This implementation reduces inertia from 0.85 to 0.35 over the search budget.
The last update uses 0.35. It keeps a fixed population and does not mutate,
breed, eliminate, or replace poor particles. Their candidate routes change.

## 5. Algorithm order

1. Randomly initialize candidate positions and small velocities.
2. Evaluate all candidates.
3. Set each personal best to its initial candidate.
4. Set global best to the best personal best.
5. For each iteration, generate random values and update all velocities.
6. Move the positions and enforce bounds.
7. Evaluate the new candidates.
8. Replace a personal memory only when its new candidate has a lower score.
9. Replace the global memory only when a better personal best exists.
10. Stop at the iteration budget, validate the best route, then optionally drive.

The population moves synchronously using the previous global memory. New
memories are selected after the batch evaluation. The best-so-far score cannot
increase, while current candidate scores can increase. Memories use `.copy()`
so changing a current position cannot accidentally change a remembered position.

## 6. Translate a robot path into a particle

Suppose the route is `start -> P1 -> P2 -> P3 -> goal`.
Encode the three variable waypoints as

\[
x=[x_1,y_1,x_2,y_2,x_3,y_3].
\]

The robot's 2D drawing shows a six-dimensional search candidate. Five waypoints
in the implemented demo produce ten dimensions. Start and goal are fixed and
never optimized. Waypoint order is part of the representation; PSO changes
coordinates rather than sorting them into an automatically correct path.

In the code:

```python
# One row of position contains every coordinate in one candidate route.
position.shape == (particles, 2 * waypoints)

# Restore x,y pairs, then prepend start and append goal.
middle = positions.reshape(len(positions), -1, 2)
routes = np.concatenate((start, middle, goal), axis=1)
```

## 7. Understand the fitness

Distance is the sum of Euclidean segment lengths:

\[
D=\sum_{j=0}^{K}\lVert P_{j+1}-P_j\rVert_2.
\]

The turn measure is

\[
S=\sum_{j=1}^{K}(1-\cos\theta_j).
\]

A straight direction contributes 0, a 90-degree bend contributes 1, and a
U-turn contributes 2. The cosine is calculated using the dot product between
adjacent segment vectors. A degenerate adjacent segment contributes 1 rather
than dividing by zero. Distance remains the main geometric term with the
default smoothness weight.

Collision cost has a large hit term plus a graded penetration term. A short
route through an obstacle should lose to a longer safe route. Our implementation
sets the hit weight above a conservative bound on every feasible route score.

The UI reports both fitness and distance because they are different quantities.
For a safe route with nonzero bending, fitness remains slightly larger than
distance. Clearance is the minimum gap from the robot's outer body to an
obstacle or world boundary; the default required gap is 1.1 units.

## 8. Why segment checks and inflation matter

Two waypoints can lie outside a circle while their connecting line passes
through it. Checking only the waypoints would falsely approve that route.

For segment endpoints `A` and `B` and obstacle center `O`, calculate

\[
t=clip\left(\frac{(O-A)\cdot(B-A)}{\lVert B-A\rVert^2},0,1\right),
\quad Q=A+t(B-A),\quad d=\lVert Q-O\rVert.
\]

Reject the segment when `d <= obstacle radius + robot radius + clearance`.
For a zero-length segment, use `A` itself as the closest point. NumPy broadcasts
these calculations over every particle, segment, and obstacle simultaneously.
The rectangle bounds account for robot size too.

This is exact analytic geometry for the modeled circular objects, up to floating
point tolerance. The animation uses the same segment route without adding a
curve that might cut through a corner.

## 9. Sanity checks using familiar functions

Sphere in two dimensions is `f(x,y)=x^2+y^2`. Its minimum is 0 at `(0,0)`.
Rastrigin is

\[
f(x,y)=20+x^2+y^2-10\cos(2\pi x)-10\cos(2\pi y).
\]

Its global minimum is also 0 at `(0,0)`, but it has many local minima. Run
`experiments.py` to see both through the same `Swarm` class. A good Sphere
result is a basic implementation check. A good Rastrigin run does not prove
PSO always finds the global optimum, nor does it prove a route is globally shortest.

## 10. Explain the code without memorizing the interface

The central implementation is:

```python
self.velocity = (
    self.inertia * self.velocity
    + s.c1 * r1 * (self.pbest - self.position)
    + s.c2 * r2 * (self.gbest - self.position)
)
self.velocity = np.clip(self.velocity, -self.max_velocity, self.max_velocity)
proposed = self.position + self.velocity
self.position = np.clip(proposed, self.lower, self.upper)
```

`r1` and `r2` have the same shape as the particle-position matrix. NumPy
broadcasts the single global-best vector across all particle rows. A Boolean
mask identifies which personal memories improve. `argmin` chooses the row
with the lowest remembered score.

The rendering code turns those arrays into lines, circles, labels, and a graph.
The event loop reads input continuously. Each frame performs a small number
of PSO steps, so pause and other controls respond during optimization.

After validation, the robot moves according to elapsed time and path arc
length. PSO waypoint velocity is an optimizer concept, not a wheel speed.

## 11. Suggested 25-slide narrative

| Slide | Main point / what to say |
|---|---|
| 1 | Title and question: how can a group discover a good route? |
| 2 | Optimization: choose a solution to minimize an objective under constraints. |
| 3 | Difficulty: obstacles, many coordinates, multiple local solutions. |
| 4 | Swarm inspiration: individuals share useful discoveries. |
| 5 | Particle: one candidate solution, position, velocity, memory. |
| 6 | Personal best: best candidate this particle has seen. |
| 7 | Global best: best candidate any swarm member has seen. |
| 8 | Velocity equation: momentum + memory + cooperation. |
| 9 | Position equation: add the newly computed velocity. |
| 10 | Parameters and randomness; explain tendencies rather than guarantees. |
| 11 | Exploration versus exploitation; show decreasing inertia. |
| 12 | Algorithm steps; movement first, memory updates after evaluation. |
| 13 | Work through the one-dimensional numerical update. |
| 14 | Sphere/Rastrigin sanity results, with known optima. |
| 15 | Application motivation: an obstacle-avoiding mobile robot. |
| 16 | Map, fixed start and goal, robot radius, and known obstacles. |
| 17 | Encode a complete route as waypoint coordinates; 2D map, 10D search. |
| 18 | Fitness combines route length, bends, and collision cost. |
| 19 | Segment collision geometry and obstacle inflation. |
| 20 | Smoothness reduces bends; turning-radius constraints are future work. |
| 21 | Live search: pause, single-step, and read the best-so-far graph. |
| 22 | Validate the final route, then drive the robot. |
| 23 | Parameter comparison over multiple seeds; distance and success rate. |
| 24 | Strengths and limits: no gradients, easy encoding, local traps, no optimality proof. |
| 25 | Key connection and applications; optional later replanning. |

For your main transition, say:

“In the function example a particle was a point. In robot navigation a particle
is an entire route. We changed the representation and score, while keeping
momentum, personal memory, and collective experience.”

## 12. Questions you may be asked

**Does PSO find the globally shortest path?** No general guarantee. This is
the best-known route within a fixed waypoint representation and iteration budget.

**Why allow colliding candidates during search?** They are proposed solutions,
not executed movements. Their high scores push the search toward feasible routes.

**Why not use only path length?** It rewards straight routes even when obstacles
block them. Constraints must influence evaluation or candidate acceptance.

**Why not make the penalty simply infinite?** A finite, sufficiently large hit
cost plus penetration severity provides useful ranking among unsafe candidates.

**Do poor particles disappear?** No. Standard PSO keeps its particles and changes
their positions; it is not the selection-and-breeding process of a genetic algorithm.

**Is pbest the particle's previous position?** It is its best position across its
history. The previous position can be worse than a remembered older position.

**Can particles temporarily move away from gbest?** Yes. Inertia, personal
attraction, and random weights act together; the current score need not improve.

**Does a flat convergence graph prove convergence to the global optimum?** No.
It only shows that the best score has stopped improving over the displayed period.

**Why is fitness not equal to distance?** Bending and collision costs are included.
For a safe path, collision cost is zero but bending cost may remain.

**Why use PSO instead of A*?** PSO provides a clear demonstration of continuous,
population-based optimization and flexible custom objectives. A* on an appropriate
graph is a strong deterministic baseline for static shortest-path tasks. Our demo
does not establish PSO as superior to it.

**Is this full autonomous navigation?** It demonstrates global geometric planning
and ideal path following on a known map. A real robot also needs sensing,
localization, control, and appropriate motion constraints.

**What changes for moving obstacles?** Pause execution, update the geometry and
start location, reset or re-evaluate old memories, search again, and validate the
new route before continuing. Actual moving-obstacle prediction requires more
than inserting a new static circle.
