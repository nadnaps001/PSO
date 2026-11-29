"""Educational NumPy PSO. This module has no graphics dependency.

Read in this order: World.metrics -> Swarm.step -> PathPlanner.
One row of Swarm.position is ONE COMPLETE PATH, not one moving robot.
"""
from dataclasses import dataclass
import numpy as np

EPS = 1e-9


@dataclass
class Settings:
    particles: int = 48
    waypoints: int = 5
    iterations: int = 350
    w_start: float = 0.85
    w_end: float = 0.35
    c1: float = 1.7
    c2: float = 1.7
    smoothness_weight: float = 0.8
    velocity_limit: float = 0.15  # Fraction of each coordinate's search range.
    seed: int = 7

    def validate(self):
        for name, minimum in (("particles", 2), ("waypoints", 1), ("iterations", 1)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("w_start", "w_end", "c1", "c2", "smoothness_weight"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.velocity_limit <= 1:
            raise ValueError("velocity_limit must be in (0, 1]")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


class World:
    """Known static 100 x 80 world; circular robot and circular obstacles.

    Inflate every obstacle by robot_radius + margin. Then test the robot's
    CENTER against those inflated circles. Units are arbitrary world units.
    """
    def __init__(self, obstacles=None, start=(8, 10), goal=(92, 70),
                 size=(100, 80), robot_radius=1.4, margin=1.1):
        self.size = np.asarray(size, dtype=float)
        self.start = np.asarray(start, dtype=float)
        self.goal = np.asarray(goal, dtype=float)
        self.robot_radius = float(robot_radius)
        self.margin = float(margin)
        if obstacles is None:
            obstacles = [(30, 25, 10), (51, 47, 12), (72, 25, 9), (76, 64, 7)]
        self.obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 3)
        if (self.size.shape != (2,) or self.start.shape != (2,)
                or self.goal.shape != (2,) or not np.all(np.isfinite(self.size))
                or not np.all(np.isfinite(self.start))
                or not np.all(np.isfinite(self.goal))
                or not np.all(np.isfinite(self.obstacles))
                or not np.isfinite(self.robot_radius) or self.robot_radius <= 0
                or not np.isfinite(self.margin) or self.margin < 0
                or np.any(self.obstacles[:, 2] <= 0)):
            raise ValueError("World geometry must be finite with positive radii")
        self.lower = np.full(2, self.robot_radius + self.margin)
        self.upper = self.size - self.lower
        if np.any(self.upper <= self.lower):
            raise ValueError("World is too small for the robot and clearance")
        for label, point in (("start", self.start), ("goal", self.goal)):
            if np.any(point < self.lower) or np.any(point > self.upper):
                raise ValueError(f"{label} is too close to a world boundary")
            if len(self.obstacles):
                distance = np.linalg.norm(self.obstacles[:, :2] - point, axis=1)
                inflated = self.obstacles[:, 2] + self.robot_radius + self.margin
                if np.any(distance <= inflated + EPS):
                    raise ValueError(f"{label} lies inside an inflated obstacle")

    def routes(self, positions):
        """(N, 2K) particle coordinates -> (N, K+2, 2) complete routes."""
        positions = np.atleast_2d(positions)
        middle = positions.reshape(len(positions), -1, 2)
        start = np.broadcast_to(self.start, (len(positions), 1, 2))
        goal = np.broadcast_to(self.goal, (len(positions), 1, 2))
        return np.concatenate((start, middle, goal), axis=1)

    def metrics(self, routes, smoothness_weight=0.8, collision_weight=1000):
        """Evaluate every segment analytically; no sampled-point collision test.

        Closest point on segment A->B to circle center O:
        t = clip(dot(O-A, B-A) / dot(B-A, B-A), 0, 1)
        closest = A + t*(B-A)
        A segment is unsafe when its distance to O <= inflated radius.
        """
        paths = np.asarray(routes, dtype=float)
        if paths.ndim == 2:
            paths = paths[None, :, :]
        if (paths.ndim != 3 or paths.shape[2] != 2 or paths.shape[1] < 2
                or not np.all(np.isfinite(paths))):
            raise ValueError("Routes must be finite arrays of shape (N, M>=2, 2)")
        vector = paths[:, 1:] - paths[:, :-1]
        lengths = np.linalg.norm(vector, axis=2)
        distance = lengths.sum(axis=1)

        # S = sum(1-cos(turn angle)): 0 straight, 1 right angle, 2 U-turn.
        dot = (vector[:, :-1] * vector[:, 1:]).sum(axis=2)
        denominator = lengths[:, :-1] * lengths[:, 1:]
        cosine = np.divide(dot, denominator, out=np.zeros_like(dot),
                           where=denominator > EPS)
        smoothness = (1 - np.clip(cosine, -1, 1)).sum(axis=1)

        hits = np.zeros(len(paths), dtype=int)
        severity = np.zeros(len(paths))
        clearance = np.full(len(paths), np.inf)
        if len(self.obstacles):
            # Broadcasting compares ALL particles x segments x obstacles.
            a = paths[:, :-1, None, :]
            ab = vector[:, :, None, :]
            center = self.obstacles[None, None, :, :2]
            square_length = (ab * ab).sum(axis=3)
            projection = ((center - a) * ab).sum(axis=3)
            t = np.divide(projection, square_length,
                          out=np.zeros_like(projection), where=square_length > EPS)
            closest = a + np.clip(t, 0, 1)[..., None] * ab
            d = np.linalg.norm(closest - center, axis=3)
            inflated = self.obstacles[:, 2] + self.robot_radius + self.margin
            hits = (d <= inflated + EPS).sum(axis=(1, 2))
            penetration = np.maximum(0, (inflated - d) / inflated)
            severity = (penetration ** 2).sum(axis=(1, 2))
            clearance = (d - self.obstacles[:, 2] - self.robot_radius).min(axis=(1, 2))

        # Bounds protect the robot from walls as well as obstacles.
        inside = np.all((paths >= self.lower) & (paths <= self.upper), axis=(1, 2))
        wall_clearance = np.minimum(paths, self.size - paths).min(axis=(1, 2))
        clearance = np.minimum(clearance, wall_clearance - self.robot_radius)
        hits = hits + (~inside).astype(int)
        penalty = collision_weight * (hits + severity)
        fitness = distance + smoothness_weight * smoothness + penalty
        return {"fitness": fitness, "distance": distance, "smoothness": smoothness,
                "penalty": penalty, "hits": hits, "clearance": clearance,
                "safe": (hits == 0)}

    def is_safe(self, route):
        return bool(self.metrics(route)["safe"][0])


@dataclass(frozen=True)
class RouteSnapshot:
    iteration: int
    route: np.ndarray
    distance: float


class Swarm:
    """General global-best PSO; objective maps (N, D) positions to N costs."""
    def __init__(self, objective, lower, upper, settings, initial=None, *, on_best=None):
        settings.validate()
        self.settings = settings
        self.objective = objective
        self.on_best = on_best
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        if (self.lower.ndim != 1 or self.lower.shape != self.upper.shape
                or not np.all(np.isfinite(self.lower))
                or not np.all(np.isfinite(self.upper))
                or np.any(self.lower >= self.upper)):
            raise ValueError("Bounds must be matching finite vectors with lower < upper")
        self.rng = np.random.default_rng(settings.seed)
        shape = (settings.particles, len(self.lower))
        self.position = self.rng.uniform(self.lower, self.upper, size=shape)
        if initial is not None:
            initial = np.asarray(initial, dtype=float)
            if initial.shape != shape or not np.all(np.isfinite(initial)):
                raise ValueError("Initial positions have the wrong shape or nonfinite values")
            self.position = np.clip(initial, self.lower, self.upper).copy()
        span = self.upper - self.lower
        self.max_velocity = settings.velocity_limit * span
        self.velocity = self.rng.uniform(-0.03, 0.03, size=shape) * span
        self.pbest = self.position.copy()
        self.pbest_cost = self._evaluate()
        best = int(np.argmin(self.pbest_cost))
        self.iteration = 0
        self._set_best(best)
        self.history = [self.gbest_cost]  # Includes iteration zero.
        self.inertia = settings.w_start

    def _set_best(self, index):
        self.gbest = self.pbest[index].copy()
        self.gbest_cost = float(self.pbest_cost[index])
        if self.on_best is not None:
            self.on_best(self.iteration, self.gbest)

    def _evaluate(self):
        costs = np.asarray(self.objective(self.position), dtype=float)
        if costs.shape != (self.settings.particles,) or not np.all(np.isfinite(costs)):
            raise ValueError("Objective must return one finite cost per particle")
        return costs

    def step(self):
        """One synchronous PSO iteration: move, evaluate, update memories."""
        if self.iteration >= self.settings.iterations:
            return
        s = self.settings
        progress = self.iteration / max(1, s.iterations - 1)
        self.inertia = s.w_start + (s.w_end - s.w_start) * progress
        r1 = self.rng.random(self.position.shape)
        r2 = self.rng.random(self.position.shape)

        # THE PSO EQUATION: momentum + personal memory + swarm cooperation.
        self.velocity = (
            self.inertia * self.velocity
            + s.c1 * r1 * (self.pbest - self.position)
            + s.c2 * r2 * (self.gbest - self.position)
        )
        self.velocity = np.clip(self.velocity, -self.max_velocity, self.max_velocity)
        proposed = self.position + self.velocity
        outside = (proposed < self.lower) | (proposed > self.upper)
        self.position = np.clip(proposed, self.lower, self.upper)
        self.velocity[outside] *= -0.5  # Damped bounce at search-space boundaries.

        cost = self._evaluate()
        improved = cost < self.pbest_cost
        self.pbest[improved] = self.position[improved]
        self.pbest_cost[improved] = cost[improved]
        best = int(np.argmin(self.pbest_cost))
        self.iteration += 1
        if self.pbest_cost[best] < self.gbest_cost:
            self._set_best(best)
        self.history.append(self.gbest_cost)


class PathPlanner:
    def __init__(self, world=None, settings=None):
        self.world = world if world is not None else World()
        self.settings = settings if settings is not None else Settings()
        self.settings.validate()
        s, w = self.settings, self.world
        lower = np.tile(w.lower, s.waypoints)
        upper = np.tile(w.upper, s.waypoints)
        # Every safe route has D <= (K+1)*world diagonal and S <= 2K.
        # A single collision MUST cost more than any feasible route's score.
        safe_upper_bound = (s.waypoints + 1) * np.linalg.norm(w.upper - w.lower)
        safe_upper_bound += 2 * s.waypoints * s.smoothness_weight
        self.collision_weight = max(1000.0, float(safe_upper_bound + 1))

        # Random broad exploration + random perturbations of a straight route.
        # Neither group is given a known collision-free solution.
        rng = np.random.default_rng(s.seed)
        initial = rng.uniform(lower, upper, (s.particles, 2 * s.waypoints))
        t = np.linspace(0, 1, s.waypoints + 2)[1:-1, None]
        line = w.start + t * (w.goal - w.start)
        n = s.particles // 2
        perturbation = rng.normal(0, 0.20, (n, s.waypoints, 2)) * (w.upper - w.lower)
        initial[:n] = (line + perturbation).reshape(n, -1)
        self.first_safe = None
        self.swarm = Swarm(self.fitness, lower, upper, s, initial, on_best=self._record_first_safe)

    def _record_first_safe(self, iteration, position):
        # The collision penalty ensures the first feasible batch produces a new global best.
        if self.first_safe is None:
            route = self.world.routes(position)[0]
            metrics = self.world.metrics(route)
            if metrics["safe"][0]:
                route.setflags(write=False)
                self.first_safe = RouteSnapshot(iteration, route, float(metrics["distance"][0]))

    def evaluate(self, positions):
        return self.world.metrics(self.world.routes(positions),
                                  self.settings.smoothness_weight, self.collision_weight)

    def fitness(self, positions):
        return self.evaluate(positions)["fitness"]

    @property
    def best_route(self):
        return self.world.routes(self.swarm.gbest)[0]

    @property
    def best_metrics(self):
        return {name: value[0].item() for name, value in self.evaluate(self.swarm.gbest).items()}

    def run(self):
        while self.swarm.iteration < self.settings.iterations:
            self.swarm.step()
        return self.best_route.copy()


def route_distances(route):
    """Distance from the start to each waypoint, including the goal."""
    vectors = np.diff(np.asarray(route, dtype=float), axis=0)
    return np.r_[0.0, np.cumsum(np.linalg.norm(vectors, axis=1))]


def point_along_route(route, distance, cumulative=None):
    """Arc-length interpolation gives constant-speed robot movement.

    Pass route_distances(route) to reuse the same distance table during playback.
    Returns (point, direction, travelled distance), skipping zero-length segments.
    """
    route = np.asarray(route, dtype=float)
    if cumulative is None:
        cumulative = route_distances(route)
    distance = float(np.clip(distance, 0, cumulative[-1]))
    at_goal = distance == cumulative[-1]
    side = "left" if at_goal else "right"  # Keep the arrival heading through duplicate endpoints.
    index = max(0, int(np.searchsorted(cumulative, distance, side=side)) - 1)
    length = cumulative[index + 1] - cumulative[index]
    if length == 0:
        return route[-1].copy(), np.array([1.0, 0.0]), distance
    vector = route[index + 1] - route[index]
    fraction = (distance - cumulative[index]) / length
    point = route[-1].copy() if at_goal else route[index] + fraction * vector
    direction = vector / np.linalg.norm(vector)
    return point, direction, distance
