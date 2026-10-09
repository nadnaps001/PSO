"""Pygame front end. Run: python simulator.py

PSO runs incrementally so the UI stays responsive. Robot motion uses a frozen,
validated route; PSO velocity is never used as the robot's physical velocity.
"""
import argparse
import csv
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame
from planner import Settings, World, PathPlanner, point_along_route

WIDTH, HEIGHT = 1280, 800
BG = (12, 19, 30)
PANEL = (20, 30, 45)
MAP_BG = (15, 26, 39)
TEXT = (231, 239, 246)
MUTED = (141, 160, 181)
MINT = (77, 224, 174)
CYAN = (90, 179, 228)
ORANGE = (242, 158, 93)
PURPLE = (179, 156, 245)
GRID = (29, 43, 59)


def export_result(planner, directory):
    """Save enough information to reproduce and inspect this run."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    world, swarm = planner.world, planner.swarm
    report = {
        "model": "Static 2D circular robot, piecewise-linear waypoint route",
        "units": "arbitrary world units",
        "settings": asdict(planner.settings),
        "world": {"size": world.size.tolist(), "start": world.start.tolist(),
                  "goal": world.goal.tolist(), "obstacles": world.obstacles.tolist(),
                  "robot_radius": world.robot_radius, "clearance_margin": world.margin},
        "iterations_completed": swarm.iteration,
        "optimization_finished": swarm.iteration == planner.settings.iterations,
        "collision_weight": planner.collision_weight,
        "metrics": planner.best_metrics,
        "route": planner.best_route.tolist(),
    }
    (directory / "route.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (directory / "convergence.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["iteration", "best_fitness"])
        writer.writerows(enumerate(swarm.history))
    return directory


class Simulator:
    def __init__(self, settings, export_directory="outputs", autoplay=False):
        self.settings = settings
        self.export_directory = export_directory
        self.autoplay = autoplay
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
        pygame.display.set_caption("PSO Robot Navigator | Momentum + Memory + Cooperation")
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.fonts = {
            "title": pygame.font.SysFont("dejavusans", 30, bold=True),
            "heading": pygame.font.SysFont("dejavusans", 22, bold=True),
            "number": pygame.font.SysFont("dejavusans", 25, bold=True),
            "body": pygame.font.SysFont("dejavusans", 15),
            "small": pygame.font.SysFont("dejavusans", 12),
        }
        self.map_rect = pygame.Rect(28, 125, 800, 640)
        self.scale = self.map_rect.width / 100
        self.buttons = {
            "start": pygame.Rect(874, 643, 169, 42),
            "drive": pygame.Rect(1055, 643, 175, 42),
            "reset": pygame.Rect(874, 695, 169, 34),
            "seed": pygame.Rect(1055, 695, 175, 34),
        }
        self.iterations_per_second = 35
        self.show_swarm = True
        self.show_baseline = True
        self.toast = ""
        self.toast_time = 0
        self.reset()

    def reset(self):
        self.planner = PathPlanner(World(), self.settings)
        self.phase = "ready"  # ready -> optimizing -> planned -> driving -> complete
        self.paused = False
        self.step_budget = 0.0
        self.travelled = 0.0
        self.execution_route = None
        self.robot_point = self.planner.world.start.copy()
        self.robot_direction = np.array([1.0, 0.0])

    def finish_search(self):
        # Independent final gate: NEVER animate an unsafe best-so-far route.
        self.phase = "planned" if self.planner.world.is_safe(self.planner.best_route) else "failed"
        self.paused = False
        self.step_budget = 0
        if self.autoplay and self.phase == "planned":
            self.drive()

    def drive(self):
        if self.phase not in ("planned", "complete"):
            return
        route = self.planner.best_route.copy()
        if not self.planner.world.is_safe(route):
            self.phase = "failed"
            return
        self.execution_route = route
        self.travelled = 0
        self.robot_point, self.robot_direction, _ = point_along_route(route, 0)
        self.paused = False
        self.phase = "driving"

    def toggle_start_pause(self):
        if self.phase == "ready":
            self.phase = "optimizing"
        elif self.phase in ("optimizing", "driving"):
            self.paused = not self.paused
            self.step_budget = 0  # Do not accumulate iterations while paused.

    def single_step(self):
        if self.phase in ("ready", "optimizing"):
            self.phase = "optimizing"
            self.paused = True
            self.step_budget = 0
            self.planner.swarm.step()
            if self.planner.swarm.iteration >= self.settings.iterations:
                self.finish_search()

    def activate(self, name):
        if name == "start":
            self.toggle_start_pause()
        elif name == "drive":
            self.drive()
        elif name == "reset":
            self.reset()
        elif name == "seed":
            self.settings.seed += 1
            self.reset()

    def export(self):
        try:
            export_result(self.planner, self.export_directory)
            self.toast = "Saved route.json + convergence.csv"
        except OSError as error:
            self.toast = "Export failed; check terminal"
            print(f"Export failed: {error}")
        self.toast_time = 4

    def logical_mouse(self, position):
        size = self.screen.get_size()
        ratio = min(size[0] / WIDTH, size[1] / HEIGHT)
        offset = ((size[0] - WIDTH * ratio) / 2, (size[1] - HEIGHT * ratio) / 2)
        return ((position[0] - offset[0]) / ratio, (position[1] - offset[1]) / ratio)

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            point = self.logical_mouse(event.pos)
            for name, rectangle in self.buttons.items():
                if rectangle.collidepoint(point):
                    self.activate(name)
        if event.type == pygame.KEYDOWN:
            key = event.key
            if key == pygame.K_ESCAPE:
                return False
            if key == pygame.K_SPACE:
                self.toggle_start_pause()
            elif key == pygame.K_n:
                self.single_step()
            elif key == pygame.K_r:
                self.reset()
            elif key == pygame.K_g:
                self.activate("seed")
            elif key == pygame.K_d:
                self.drive()
            elif key == pygame.K_s:
                self.show_swarm = not self.show_swarm
            elif key == pygame.K_b:
                self.show_baseline = not self.show_baseline
            elif key == pygame.K_e:
                self.export()
            elif key in (pygame.K_1, pygame.K_2, pygame.K_3):
                self.iterations_per_second = {pygame.K_1: 15, pygame.K_2: 35, pygame.K_3: 90}[key]
        return True

    def update(self, elapsed):
        elapsed = min(elapsed, 0.1)  # Avoid a big jump after dragging the window.
        self.toast_time = max(0, self.toast_time - elapsed)
        if self.paused:
            return
        if self.phase == "optimizing":
            self.step_budget += elapsed * self.iterations_per_second
            steps = min(int(self.step_budget), 12)
            self.step_budget -= steps
            for _ in range(steps):
                self.planner.swarm.step()
                if self.planner.swarm.iteration >= self.settings.iterations:
                    self.finish_search()
                    break
        elif self.phase == "driving":
            # Constant physical speed (12 world units/second), unrelated to PSO.
            self.travelled += 12 * elapsed
            self.robot_point, self.robot_direction, self.travelled = point_along_route(
                self.execution_route, self.travelled)
            total = np.linalg.norm(np.diff(self.execution_route, axis=0), axis=1).sum()
            if self.travelled >= total:
                self.phase = "complete"

    def xy(self, point):
        # World y increases upwards; screen y increases downwards.
        return (round(self.map_rect.left + point[0] * self.scale),
                round(self.map_rect.bottom - point[1] * self.scale))

    def text(self, value, x, y, style="body", color=TEXT, center=False):
        surface = self.fonts[style].render(str(value), True, color)
        rectangle = surface.get_rect()
        rectangle.midtop = (x, y) if center else rectangle.midtop
        if not center:
            rectangle.topleft = (x, y)
        self.canvas.blit(surface, rectangle)

    def dashed_line(self, start, end, color, width=1):
        start, end = np.asarray(start, float), np.asarray(end, float)
        length = np.linalg.norm(end - start)
        if length == 0:
            return
        direction = (end - start) / length
        for offset in np.arange(0, length, 14):
            a = tuple(np.rint(start + offset * direction).astype(int))
            b = tuple(np.rint(start + min(offset + 7, length) * direction).astype(int))
            pygame.draw.line(self.canvas, color, a, b, width)

    def draw_map(self):
        w = self.planner.world
        pygame.draw.rect(self.canvas, MAP_BG, self.map_rect, border_radius=14)
        # Clip map drawing so no candidate line can spill into the interface.
        self.canvas.set_clip(self.map_rect.inflate(-2, -2))
        for x in range(10, 100, 10):
            pygame.draw.line(self.canvas, GRID, self.xy((x, 0)), self.xy((x, 80)))
        for y in range(10, 80, 10):
            pygame.draw.line(self.canvas, GRID, self.xy((0, y)), self.xy((100, y)))
        if self.show_baseline:
            self.dashed_line(self.xy(w.start), self.xy(w.goal), (72, 85, 102))

        halos = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        for x, y, radius in w.obstacles:
            center = self.xy((x, y))
            inflated = round((radius + w.robot_radius + w.margin) * self.scale)
            pygame.draw.circle(halos, (*ORANGE, 20), center, inflated)
            pygame.draw.circle(halos, (*ORANGE, 95), center, inflated, 1)
        self.canvas.blit(halos, (0, 0))

        if self.show_swarm and self.phase in ("ready", "optimizing"):
            paths = self.planner.world.routes(self.planner.swarm.position)
            safe = self.planner.evaluate(self.planner.swarm.position)["safe"]
            layer = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            for route, is_safe in zip(paths, safe):
                color = (*CYAN, 42) if is_safe else (*ORANGE, 22)
                pygame.draw.lines(layer, color, False, [self.xy(p) for p in route], 1)
            self.canvas.blit(layer, (0, 0))

        for index, (x, y, radius) in enumerate(w.obstacles, start=1):
            center = self.xy((x, y))
            pygame.draw.circle(self.canvas, (75, 52, 44), center, round(radius * self.scale))
            pygame.draw.circle(self.canvas, (159, 106, 73), center, round(radius * self.scale), 2)
            self.text(f"O{index:02}", center[0], center[1] - 9, "body", ORANGE, True)

        route = self.planner.best_route
        color = MINT if self.planner.best_metrics["safe"] else ORANGE
        pygame.draw.lines(self.canvas, color, False, [self.xy(p) for p in route], 3)
        for index, point in enumerate(route[1:-1], start=1):
            pygame.draw.circle(self.canvas, BG, self.xy(point), 5)
            pygame.draw.circle(self.canvas, color, self.xy(point), 5, 2)
            if not self.show_swarm or self.phase in ("planned", "driving", "complete"):
                self.text(f"P{index}", self.xy(point)[0] + 8, self.xy(point)[1] - 18,
                          "small", color)

        for point, name, tint in ((w.start, "START", MINT), (w.goal, "GOAL", PURPLE)):
            center = self.xy(point)
            pygame.draw.circle(self.canvas, tint, center, 16, 2)
            pygame.draw.circle(self.canvas, tint, center, 4)
            self.text(name, center[0], center[1] - 38, "small", tint, True)

        center = self.xy(self.robot_point)
        radius = round(w.robot_radius * self.scale)
        pygame.draw.circle(self.canvas, (12, 44, 41), center, radius + 3)
        pygame.draw.circle(self.canvas, MINT, center, radius)
        pygame.draw.circle(self.canvas, TEXT, center, radius, 2)
        # A short nose line shows the robot's heading.
        tip = self.xy(self.robot_point + self.robot_direction * w.robot_radius)
        pygame.draw.line(self.canvas, BG, center, tip, 3)
        self.canvas.set_clip(None)
        pygame.draw.rect(self.canvas, GRID, self.map_rect, 1, border_radius=14)
        self.text("100 x 80 world units", 42, 742, "small", MUTED)
        if self.phase == "complete":
            pygame.draw.rect(self.canvas, (24, 60, 52), (270, 142, 318, 38), border_radius=19)
            self.text("Destination reached", 429, 150, "body", MINT, True)

    def metric_card(self, x, y, label, value, color=TEXT):
        pygame.draw.rect(self.canvas, (27, 40, 57), (x, y, 172, 70), border_radius=10)
        self.text(label, x + 13, y + 9, "small", MUTED)
        self.text(value, x + 13, y + 28, "number", color)

    def draw_graph(self):
        rect = pygame.Rect(882, 507, 340, 82)
        history = np.asarray(self.planner.swarm.history)
        log_cost = np.log1p(history)
        low, high = float(log_cost.min()), float(log_cost.max())
        high = max(high, low + 0.01)
        for offset in (0, 0.5, 1):
            y = rect.bottom - int(offset * rect.height)
            pygame.draw.line(self.canvas, GRID, (rect.left, y), (rect.right, y))
        if len(history) > 1:
            points = [(rect.left + i * rect.width / self.settings.iterations,
                       rect.bottom - (value - low) / (high - low) * rect.height)
                      for i, value in enumerate(log_cost)]
            pygame.draw.lines(self.canvas, MINT, False, points, 2)
            pygame.draw.circle(self.canvas, MINT, (round(points[-1][0]), round(points[-1][1])), 3)
        self.text("0", rect.left, 597, "small", MUTED)
        self.text(str(self.settings.iterations), rect.right - 28, 597, "small", MUTED)
        self.text("log(1 + fitness)  /  iteration", 957, 597, "small", MUTED)

    def button(self, name, label, enabled=True, primary=False):
        rect = self.buttons[name]
        hovered = rect.collidepoint(self.logical_mouse(pygame.mouse.get_pos()))
        color = MINT if primary and enabled else (38, 55, 74)
        if hovered and enabled and not primary:
            color = (51, 73, 95)
        if not enabled:
            color = (27, 39, 53)
        pygame.draw.rect(self.canvas, color, rect, border_radius=8)
        tint = BG if primary and enabled else TEXT if enabled else (92, 111, 132)
        self.text(label, rect.centerx, rect.top + (10 if rect.height > 35 else 7),
                  "body" if rect.height > 35 else "small", tint, True)

    def draw_sidebar(self):
        p, s = self.planner, self.planner.swarm
        m = p.best_metrics
        pygame.draw.rect(self.canvas, PANEL, (852, 125, 400, 640), border_radius=14)
        self.text("02 / ROBOT EXECUTION" if self.phase in ("driving", "complete")
                  else "01 / PSO OPTIMIZATION", 874, 146, "small", MINT)
        labels = {"ready": "Ready to optimize", "optimizing": "Searching routes...",
                  "planned": "Route validated", "driving": "Robot navigating...",
                  "complete": "Goal reached", "failed": "No safe route found"}
        self.text("Paused" if self.paused else labels[self.phase], 874, 173, "heading")
        self.text("One particle = one complete route", 874, 210, "body", MUTED)
        self.metric_card(874, 246, "ITERATION", f"{s.iteration} / {self.settings.iterations}")
        self.metric_card(1058, 246, "BEST FITNESS", f"{m['fitness']:,.2f}")
        self.metric_card(874, 326, "PATH LENGTH", f"{m['distance']:.2f} u")
        self.metric_card(1058, 326, "MIN. BODY CLEARANCE", f"{m['clearance']:.2f} u",
                         MINT if m['safe'] else ORANGE)
        safety_text = ("Collision-free  /  penalty 0" if m["safe"]
                       else f"Unsafe best  /  {m['hits']} segment-obstacle hits")
        self.text(safety_text, 874, 408, "body", MINT if m["safe"] else ORANGE)
        self.text(f"{self.settings.particles} particles   |   {self.settings.waypoints} waypoints   |   seed {self.settings.seed}",
                  874, 436, "small", MUTED)
        self.text(f"w {s.inertia:.2f}   c1 {self.settings.c1:g}   c2 {self.settings.c2:g}   |   {self.iterations_per_second} iter/s",
                  874, 458, "small", MUTED)
        self.text("BEST-SO-FAR CONVERGENCE", 874, 485, "small", TEXT)
        self.draw_graph()
        start_label = ("Start search" if self.phase == "ready" else "Resume" if self.paused
                       else "Pause" if self.phase in ("optimizing", "driving") else "Search finished")
        self.button("start", start_label, self.phase in ("ready", "optimizing", "driving"), True)
        self.button("drive", "Replay robot" if self.phase == "complete" else "Drive robot",
                    self.phase in ("planned", "complete"))
        self.button("reset", "Reset same seed  [R]")
        self.button("seed", "New random seed  [G]")
        self.text(self.toast if self.toast_time else "SPACE pause   N step   D drive   E export",
                  874, 742, "small", MINT if self.toast_time else MUTED)

    def draw(self):
        self.canvas.fill(BG)
        self.text("PSO Robot Navigator", 28, 24, "title")
        self.text("Momentum + memory + cooperation", 29, 67, "body", MUTED)
        self.text("STATIC WORLD / KNOWN OBSTACLES", 942, 32, "small", MUTED)
        self.text("Search first. Validate. Then drive.", 942, 55, "body", MINT)
        for x, color, label in ((29, CYAN, "Candidate paths"), (205, MINT, "Best safe route"),
                                (381, ORANGE, "Obstacle + clearance halo")):
            pygame.draw.circle(self.canvas, color, (x + 5, 109), 4)
            self.text(label, x + 17, 100, "small", MUTED)
        self.draw_map()
        self.draw_sidebar()
        self.text("S show/hide swarm   B baseline   1 / 2 / 3 search speed   ESC quit", 28, 776,
                  "small", MUTED)
        size = self.screen.get_size()
        ratio = min(size[0] / WIDTH, size[1] / HEIGHT)
        scaled = (max(1, round(WIDTH * ratio)), max(1, round(HEIGHT * ratio)))
        image = pygame.transform.smoothscale(self.canvas, scaled)
        self.screen.fill(BG)
        self.screen.blit(image, ((size[0] - scaled[0]) // 2, (size[1] - scaled[1]) // 2))
        pygame.display.flip()

    def run(self):
        if self.autoplay:
            self.phase = "optimizing"
        running = True
        while running:
            elapsed = self.clock.tick(60) / 1000
            for event in pygame.event.get():
                if not self.handle_event(event):
                    running = False
            self.update(elapsed)
            self.draw()


def arguments():
    parser = argparse.ArgumentParser(description="Educational PSO robot path-planning simulator")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--particles", type=int, default=48)
    parser.add_argument("--waypoints", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=350)
    parser.add_argument("--w-start", type=float, default=0.85)
    parser.add_argument("--w-end", type=float, default=0.35)
    parser.add_argument("--c1", type=float, default=1.7)
    parser.add_argument("--c2", type=float, default=1.7)
    parser.add_argument("--smoothness", type=float, default=0.8)
    parser.add_argument("--export", default="outputs", help="Folder for JSON and CSV exports")
    parser.add_argument("--autoplay", action="store_true", help="Automatically search, then drive")
    parser.add_argument("--headless", action="store_true", help="Optimize and export without a window")
    parser.add_argument("--snapshot", help="Save a PNG of the final interface in headless mode")
    return parser.parse_args()


def main():
    args = arguments()
    settings = Settings(seed=args.seed, particles=args.particles, waypoints=args.waypoints,
                        iterations=args.iterations, w_start=args.w_start, w_end=args.w_end,
                        c1=args.c1, c2=args.c2, smoothness_weight=args.smoothness)
    try:
        settings.validate()
    except ValueError as error:
        raise SystemExit(f"Invalid settings: {error}") from error
    if args.headless:
        planner = PathPlanner(settings=settings)
        planner.run()
        export_result(planner, args.export)
        print(json.dumps(planner.best_metrics, indent=2))
        if args.snapshot:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            pygame.display.init()
            pygame.font.init()
            app = Simulator(settings, args.export)
            app.planner = planner
            app.finish_search()
            app.draw()
            destination = Path(args.snapshot)
            destination.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(app.canvas, destination)
            pygame.quit()
        if not planner.best_metrics["safe"]:
            raise SystemExit(2)
        return
    pygame.display.init()
    pygame.font.init()
    try:
        Simulator(settings, args.export, args.autoplay).run()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
