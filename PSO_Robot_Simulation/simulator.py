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
from planner import Settings, World, PathPlanner, point_along_route, route_distances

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
REMAINING = (71, 119, 125)
ROBOT_SPEED = 12.0  # World units per second.


def export_result(planner, directory):
    """Save enough information to reproduce and inspect this run."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    world, swarm = planner.world, planner.swarm
    first = planner.first_safe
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
        "first_safe": ({"iteration": first.iteration, "distance": first.distance,
                        "route": first.route.tolist()} if first else None),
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
        installed = set(pygame.font.get_fonts())
        family = next((name for name in ("inter", "dejavusans", "tahoma", "helvetica")
                       if name in installed), None)
        self.fonts = {
            "title": pygame.font.SysFont(family, 32, bold=True),
            "heading": pygame.font.SysFont(family, 24, bold=True),
            "number": pygame.font.SysFont(family, 25, bold=True),
            "display": pygame.font.SysFont(family, 42, bold=True),
            "body": pygame.font.SysFont(family, 16),
            "small": pygame.font.SysFont(family, 13),
        }
        self.map_rect = pygame.Rect(28, 125, 800, 640)
        self.scale = self.map_rect.width / 100
        self.buttons = {
            "compare": pygame.Rect(658, 88, 170, 29),
            "full": pygame.Rect(1070, 462, 74, 27),
            "recent": pygame.Rect(1148, 462, 82, 27),
            "start": pygame.Rect(874, 643, 169, 42),
            "drive": pygame.Rect(1055, 643, 175, 42),
            "reset": pygame.Rect(874, 695, 169, 34),
            "seed": pygame.Rect(1055, 695, 175, 34),
        }
        self.iterations_per_second = 35
        self.show_swarm = True
        self.show_baseline = True
        self.show_first_safe = True
        self.recent_chart = False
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
        self.execution_distances = None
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
        self.execution_distances = route_distances(route)
        self.travelled = 0
        self.robot_point, self.robot_direction, _ = point_along_route(route, 0, self.execution_distances)
        self.paused = False
        self.phase = "driving" if self.execution_distances[-1] else "complete"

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
        elif name == "compare" and self.planner.first_safe is not None:
            self.show_first_safe = not self.show_first_safe
        elif name in ("full", "recent") and self.execution_route is None:
            self.recent_chart = name == "recent"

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
            elif key == pygame.K_f:
                self.activate("compare")
            elif key == pygame.K_z:
                self.activate("full" if self.recent_chart else "recent")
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
            self.robot_point, self.robot_direction, self.travelled = point_along_route(
                self.execution_route, self.travelled + ROBOT_SPEED * elapsed, self.execution_distances)
            if self.travelled >= self.execution_distances[-1]:
                self.phase = "complete"

    def xy(self, point):
        # World y increases upwards; screen y increases downwards.
        return (round(self.map_rect.left + point[0] * self.scale),
                round(self.map_rect.bottom - point[1] * self.scale))

    def text(self, value, x, y, style="body", color=TEXT, center=False):
        surface = self.fonts[style].render(str(value), True, color)
        rectangle = surface.get_rect(midtop=(x, y)) if center else surface.get_rect(topleft=(x, y))
        self.canvas.blit(surface, rectangle)

    def dashed_line(self, start, end, color, width=1):
        start = pygame.Vector2(start)
        vector = pygame.Vector2(end) - start
        length = vector.length()
        if length == 0:
            return
        direction = vector / length
        for offset in range(0, int(np.ceil(length)), 14):
            a = start + offset * direction
            b = start + min(offset + 7, length) * direction
            pygame.draw.line(self.canvas, color, a, b, width)

    def draw_map(self, metrics):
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

        first = self.planner.first_safe
        if self.show_first_safe and first is not None:
            first_pixels = [self.xy(p) for p in first.route]
            for start, end in zip(first_pixels, first_pixels[1:]):
                self.dashed_line(start, end, PURPLE, 2)

        driving = self.execution_route is not None
        route = self.execution_route if driving else self.planner.best_route
        pixels = [self.xy(p) for p in route]
        color = MINT if metrics["safe"] else ORANGE
        if driving:
            pygame.draw.lines(self.canvas, REMAINING, False, pixels, 3)
            visited = self.execution_distances.searchsorted(self.travelled, side="right")
            trail = pixels[:visited] + [self.xy(self.robot_point)]
            pygame.draw.lines(self.canvas, MINT, False, trail, 5)
        else:
            visited = len(pixels)
            pygame.draw.lines(self.canvas, color, False, pixels, 4)
        for index, center in enumerate(pixels[1:-1], start=1):
            tint = REMAINING if index >= visited else color
            pygame.draw.circle(self.canvas, MAP_BG, center, 5)
            pygame.draw.circle(self.canvas, tint, center, 5, 2)
            if not self.show_swarm or self.phase in ("planned", "driving", "complete"):
                self.text(f"P{index}", center[0] + 8, center[1] - 20, "small", tint)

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

    def metric_card(self, x, y, label, value, color=TEXT):
        pygame.draw.rect(self.canvas, (27, 40, 57), (x, y, 172, 70), border_radius=10)
        self.text(label, x + 13, y + 9, "small", MUTED)
        self.text(value, x + 13, y + 28, "number", color)

    def draw_graph(self):
        swarm = self.planner.swarm
        start = max(0, swarm.iteration - 50) if self.recent_chart else 0
        end = swarm.iteration if self.recent_chart else self.settings.iterations
        history = np.asarray(swarm.history[start:])
        values = history if self.recent_chart else np.log1p(history)
        rect = pygame.Rect(948, 520, 274, 71)
        self.text("Convergence", 874, 461, "body")
        self.text("Fitness  /  " + ("linear scale" if self.recent_chart else "log scale"),
                  874, 485, "small", MUTED)
        self.button("full", "Full run", selected=not self.recent_chart)
        self.button("recent", "Last 50", selected=self.recent_chart)
        for y in (rect.top, rect.centery, rect.bottom):
            pygame.draw.line(self.canvas, GRID, (rect.left, y), (rect.right, y))

        # Best-so-far fitness is monotonic. Label a flat window with its actual value.
        xs = rect.left + np.arange(len(values)) * rect.width / max(1, end - start)
        span = values[0] - values[-1]
        if span > 0:
            ys = rect.top + (values[0] - values) / span * rect.height
            digits = int(np.clip(1 - np.floor(np.log10(history[0] - history[-1])), 0, 8))
            ticks = [(rect.top, history[0]), (rect.bottom, history[-1])]
        else:
            ys = np.full(len(values), rect.centery)
            digits = 2
            ticks = [(rect.centery, history[0])]
        for y, value in ticks:
            label = f"{value:,.{digits}f}"
            self.text(label, rect.left - 8 - self.fonts["small"].size(label)[0],
                      y - self.fonts["small"].get_height() // 2, "small", MUTED)
        points = list(zip(xs.round().astype(int), ys.round().astype(int)))
        if len(history) > 1:
            pygame.draw.lines(self.canvas, MINT, False, points, 2)
        pygame.draw.circle(self.canvas, MINT, points[-1], 3)
        first = self.planner.first_safe
        if first is not None and start <= first.iteration <= swarm.iteration:
            x, y = points[first.iteration - start]
            self.dashed_line((x, rect.top), (x, rect.bottom), PURPLE)
            pygame.draw.circle(self.canvas, PURPLE, (x, y), 4)
            label = f"First safe · {first.iteration}"
            label_x = min(x + 6, rect.right - self.fonts["small"].size(label)[0])
            self.text(label, label_x, rect.top - 20, "small", PURPLE)
        self.text(str(start), rect.left, 599, "small", MUTED)
        self.text("Iteration", rect.centerx, 599, "small", MUTED, True)
        if end != start:
            self.text(str(end), rect.right - self.fonts["small"].size(str(end))[0], 599, "small", MUTED)

    def button(self, name, label, enabled=True, primary=False, selected=False):
        rect = self.buttons[name]
        hovered = rect.collidepoint(self.logical_mouse(pygame.mouse.get_pos()))
        if not enabled:
            color, tint = (27, 39, 53), (119, 137, 157)
        elif primary:
            color, tint = MINT, BG
        elif selected:
            color, tint = (39, 66, 71), MINT
        else:
            color = (51, 73, 95) if hovered else (38, 55, 74)
            tint = TEXT
        pygame.draw.rect(self.canvas, color, rect, border_radius=8)
        if enabled and selected:
            pygame.draw.line(self.canvas, MINT, (rect.left + 9, rect.bottom - 2),
                             (rect.right - 9, rect.bottom - 2), 2)
        style = "body" if rect.height > 35 else "small"
        self.text(label, rect.centerx, rect.centery - self.fonts[style].get_height() // 2,
                  style, tint, True)

    def draw_comparison(self, distance, y):
        self.text("FIRST SAFE ROUTE", 874, y, "small", PURPLE)
        first = self.planner.first_safe
        if first is None:
            message = "No safe route recorded" if self.phase == "failed" else "Waiting for a collision-free route"
            self.text(message, 874, y + 18, "body", MUTED)
            return
        self.text(f"Iteration {first.iteration}  ·  {first.distance:.2f} u", 874, y + 18)
        change = "Same length"
        if distance != first.distance:
            difference = abs(distance - first.distance)
            if first.distance:
                percent = 100 * difference / first.distance
                amount = f"{percent:.1f}%" if percent >= 0.05 else "<0.1%"
            else:
                amount = f"{difference:.2f} u"
            direction = "shorter" if distance < first.distance else "longer"
            change = f"Best is {amount} {direction}"
        self.text(change, 1230 - self.fonts["body"].size(change)[0], y + 18, "body", TEXT)

    def draw_search_stats(self, m):
        safety_text = ("Collision-free" if m["safe"] else
                       f"{m['hits']} unsafe contact" + ("" if m["hits"] == 1 else "s"))
        self.text(safety_text, 874, 210, "body", MINT if m["safe"] else ORANGE)
        iteration = self.planner.swarm.iteration
        self.metric_card(874, 246, "ITERATION", f"{iteration} / {self.settings.iterations}")
        self.metric_card(1058, 246, "BEST FITNESS", f"{m['fitness']:,.2f}")
        self.metric_card(874, 326, "PATH LENGTH", f"{m['distance']:.2f} u")
        self.metric_card(1058, 326, "MIN. BODY CLEARANCE", f"{m['clearance']:.2f} u",
                         MINT if m['safe'] else ORANGE)
        self.draw_graph()

    def draw_drive_stats(self):
        total = self.execution_distances[-1]
        fraction = self.travelled / total if total else 1.0
        self.text(f"Robot position    x {self.robot_point[0]:.1f}    y {self.robot_point[1]:.1f}",
                  874, 210, "body", MUTED)
        pygame.draw.rect(self.canvas, (26, 48, 53), (874, 246, 356, 137), border_radius=10)
        self.text("DISTANCE TO GOAL ALONG ROUTE", 888, 256, "small", MUTED)
        self.text(f"{total - self.travelled:.2f} u", 887, 275, "display", MINT)
        bar = pygame.Rect(888, 343, 328, 7)
        pygame.draw.rect(self.canvas, REMAINING, bar, border_radius=3)
        filled = bar.copy()
        filled.width = round(fraction * bar.width)
        if filled.width:
            pygame.draw.rect(self.canvas, MINT, filled, border_radius=3)
        self.text(f"{int(fraction * 100)}% complete", 888, 356, "small", TEXT)
        self.metric_card(874, 398, "DISTANCE TRAVELED", f"{self.travelled:.2f} u")
        self.metric_card(1058, 398, "ROUTE LENGTH", f"{total:.2f} u")

    def draw_sidebar(self, metrics):
        driving = self.execution_route is not None
        pygame.draw.rect(self.canvas, PANEL, (852, 125, 400, 640), border_radius=14)
        self.text("ROBOT EXECUTION" if driving else "SWARM OPTIMIZATION", 874, 146, "small", MINT)
        labels = {"ready": "Ready to optimize", "optimizing": "Searching routes",
                  "planned": "Route validated", "driving": "Robot navigating",
                  "complete": "Goal reached", "failed": "No safe route found"}
        status = labels[self.phase]
        if self.paused:
            status = "Drive paused" if driving else "Search paused"
        self.text(status, 874, 173, "heading")
        if driving:
            self.draw_drive_stats()
        else:
            self.draw_search_stats(metrics)
        self.draw_comparison(metrics["distance"], 496 if driving else 404)
        start_label = {"ready": "Start search", "planned": "Search finished",
                       "failed": "Search finished", "complete": "Drive complete"}.get(
                           self.phase, "Resume" if self.paused else "Pause")
        self.button("start", start_label, self.phase in ("ready", "optimizing", "driving"), True)
        self.button("drive", "Replay robot" if self.phase == "complete" else "Drive robot",
                    self.phase in ("planned", "complete"), primary=True)
        self.button("reset", "Reset same seed  [R]")
        self.button("seed", "Next seed  [G]")
        shortcuts = {"ready": "SPACE start    N step", "optimizing": "SPACE pause / resume    N step",
                     "planned": "D drive", "failed": "G next seed", "driving": "SPACE pause / resume",
                     "complete": "D replay"}[self.phase] + "    E export"
        self.text(self.toast if self.toast_time else shortcuts,
                  874, 742, "small", MINT if self.toast_time else MUTED)

    def draw_legend(self, safe):
        if self.execution_route is not None:
            entries = [("Traveled", MINT), ("Remaining", REMAINING)]
        else:
            entries = [("Best safe route", MINT)] if safe else [("Best candidate", ORANGE)]
            if self.show_swarm and self.phase in ("ready", "optimizing"):
                entries.append(("Swarm routes", CYAN))
        first_available = self.planner.first_safe is not None
        if first_available and self.show_first_safe:
            entries.append(("First safe route", PURPLE))
        x = 28
        for label, color in entries:
            if color == PURPLE:
                self.dashed_line((x, 104), (x + 23, 104), color, 2)
            elif color == CYAN:
                pygame.draw.line(self.canvas, CYAN, (x, 102), (x + 23, 102))
                pygame.draw.line(self.canvas, ORANGE, (x, 106), (x + 23, 106))
            else:
                pygame.draw.line(self.canvas, color, (x, 104), (x + 23, 104), 3)
            self.text(label, x + 31, 94, "small", MUTED)
            x += self.fonts["small"].size(label)[0] + 51
        pygame.draw.circle(self.canvas, ORANGE, (x + 6, 104), 6, 1)
        self.text("Clearance halo", x + 20, 94, "small", MUTED)
        label = "Hide first safe  [F]" if first_available and self.show_first_safe else "Show first safe  [F]"
        self.button("compare", label, enabled=first_available, selected=first_available and self.show_first_safe)

    def draw(self):
        self.canvas.fill(BG)
        self.text("PSO Robot Navigator", 28, 15, "title")
        self.text("Particle swarm path planning  ·  One particle per route", 29, 62, "body", MUTED)
        s = self.settings
        self.text(f"Seed {s.seed}   ·   {s.particles} particles   ·   {s.waypoints} waypoints", 874, 26)
        if self.execution_route is None:
            detail = f"Inertia {self.planner.swarm.inertia:.2f}    c1 {s.c1:g}    c2 {s.c2:g}    ·    {self.iterations_per_second} iter/s"
            shortcuts = "S swarm    B baseline    Z chart range    1 / 2 / 3 search speed    ESC quit"
        else:
            detail = f"Drive speed {ROBOT_SPEED:g} u/s    ·    Required clearance {self.planner.world.margin:g} u"
            shortcuts = "B baseline    F first safe route    ESC quit"
        self.text(detail, 874, 55, "small", MUTED)
        metrics = self.planner.best_metrics
        self.draw_legend(metrics["safe"])
        self.draw_map(metrics)
        self.draw_sidebar(metrics)
        self.text(shortcuts, 28, 773, "small", MUTED)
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
