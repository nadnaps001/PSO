"""Meaningful geometry, optimization, and simulator checks; no pytest needed.

Run: python checks.py
The Pygame checks use SDL's dummy display, so no visible window is needed.
"""
import json
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from planner import World, Settings, Swarm, PathPlanner, point_along_route


class GeometryChecks(unittest.TestCase):
    def setUp(self):
        self.world = World([(10, 10, 2)], start=(2, 10), goal=(18, 10),
                           size=(20, 20), robot_radius=0.5, margin=0.5)

    def test_safe_endpoints_do_not_hide_segment_collision(self):
        self.assertFalse(self.world.is_safe([[2, 10], [18, 10]]))

    def test_tangent_is_rejected(self):
        self.assertFalse(self.world.is_safe([[2, 13], [18, 13]]))
        self.assertTrue(self.world.is_safe([[2, 13.00001], [18, 13.00001]]))

    def test_robot_radius_and_margin_are_included(self):
        # Centerline misses the physical circle (r=2), but not inflated r=3.
        self.assertFalse(self.world.is_safe([[2, 12.5], [18, 12.5]]))

    def test_projection_is_clamped_to_segment_endpoints(self):
        self.assertTrue(self.world.is_safe([[2, 10], [6, 10]]))

    def test_zero_length_segment_and_batched_metrics(self):
        routes = np.array([[[10, 10], [10, 10]], [[2, 2], [2, 2]]])
        result = self.world.metrics(routes)
        self.assertEqual(result["safe"].tolist(), [False, True])
        self.assertTrue(np.all(np.isfinite(result["fitness"])))

    def test_robot_body_cannot_cross_boundary(self):
        self.assertFalse(self.world.is_safe([[0.2, 2], [0.2, 18]]))

    def test_invalid_start_and_nonfinite_routes_are_rejected(self):
        with self.assertRaises(ValueError):
            World([(8, 10, 3)])
        with self.assertRaises(ValueError):
            self.world.metrics([[2, 2], [np.nan, 3]])

    def test_smoothness_has_expected_meaning(self):
        world = World([], start=(2, 2), goal=(18, 18), size=(20, 20), robot_radius=0.5, margin=0)
        straight = world.metrics([[2, 2], [10, 10], [18, 18]])["smoothness"][0]
        right = world.metrics([[2, 2], [10, 2], [10, 10]])["smoothness"][0]
        self.assertAlmostEqual(straight, 0)
        self.assertAlmostEqual(right, 1)


class OptimizationChecks(unittest.TestCase):
    def test_first_safe_snapshot_survives_later_improvements(self):
        planner = PathPlanner()
        self.assertIsNone(planner.first_safe)
        for _ in range(5):
            planner.swarm.step()
        first = planner.first_safe
        self.assertEqual(first.iteration, 5)
        expected = planner.best_route.copy()
        self.assertAlmostEqual(first.distance, planner.best_metrics["distance"])
        planner.run()
        self.assertIs(planner.first_safe, first)
        np.testing.assert_array_equal(first.route, expected)
        self.assertTrue(planner.world.is_safe(first.route))
        self.assertLess(planner.best_metrics["distance"], first.distance)

    def test_first_safe_at_initialization_and_absent_after_failure(self):
        planner = PathPlanner(settings=Settings(seed=9))
        self.assertEqual(planner.first_safe.iteration, 0)
        np.testing.assert_array_equal(planner.first_safe.route, planner.best_route)
        failed = PathPlanner(settings=Settings(iterations=1))
        failed.run()
        self.assertIsNone(failed.first_safe)

    def test_default_seed_and_other_seeds_find_safe_routes(self):
        for seed in (7, 0, 1, 2, 3, 4, 5, 6, 8, 9):
            planner = PathPlanner(settings=Settings(seed=seed))
            initial = planner.swarm.gbest_cost
            route = planner.run()
            with self.subTest(seed=seed):
                self.assertTrue(planner.world.is_safe(route))
                self.assertLess(planner.swarm.gbest_cost, initial)
                self.assertTrue(np.all(np.diff(planner.swarm.history) <= 0))
                self.assertTrue(np.allclose(route[0], planner.world.start))
                self.assertTrue(np.allclose(route[-1], planner.world.goal))

    def test_same_seed_is_repeatable(self):
        a, b = PathPlanner(), PathPlanner()
        np.testing.assert_array_equal(a.run(), b.run())
        np.testing.assert_array_equal(a.swarm.history, b.swarm.history)

    def test_large_smoothness_weight_cannot_outweigh_safety(self):
        world = World([(10, 10, 2)], start=(2, 10), goal=(18, 10),
                      size=(20, 20), robot_radius=0.5, margin=0.5)
        planner = PathPlanner(world, Settings(waypoints=1, smoothness_weight=100000))
        safe, unsafe = planner.fitness(np.array([[10, 17], [10, 10]]))
        self.assertLess(safe, unsafe)
        self.assertGreater(planner.collision_weight, 1000)

    def test_sphere_sanity_check(self):
        swarm = Swarm(lambda x: (x*x).sum(axis=1), [-5, -5], [5, 5], Settings())
        for _ in range(swarm.settings.iterations):
            swarm.step()
        self.assertLess(swarm.gbest_cost, 1e-8)

    def test_bounds_velocity_and_iteration_budget(self):
        planner = PathPlanner(settings=Settings(iterations=20))
        planner.run()
        swarm = planner.swarm
        self.assertTrue(np.all(swarm.position >= swarm.lower))
        self.assertTrue(np.all(swarm.position <= swarm.upper))
        self.assertTrue(np.all(np.abs(swarm.velocity) <= swarm.max_velocity))
        swarm.step()
        self.assertEqual(swarm.iteration, 20)
        self.assertEqual(len(swarm.history), 21)

    def test_invalid_settings_rejected(self):
        for settings in (Settings(particles=0), Settings(iterations=0), Settings(c1=float('nan'))):
            with self.assertRaises(ValueError):
                PathPlanner(settings=settings)


class RobotChecks(unittest.TestCase):
    def test_arc_length_interpolation_and_duplicate_waypoints(self):
        route = np.array([[2, 2], [2, 2], [5, 2], [5, 6]])
        point, direction, distance = point_along_route(route, 5)
        np.testing.assert_allclose(point, [5, 4])
        np.testing.assert_allclose(direction, [0, 1])
        point, _, distance = point_along_route(route, 100)
        np.testing.assert_allclose(point, route[-1])
        self.assertEqual(distance, 7)
        point, direction, distance = point_along_route(np.vstack([route, route[-1]]), 100)
        np.testing.assert_array_equal(point, route[-1])
        np.testing.assert_allclose(direction, [0, 1])
        self.assertEqual(distance, 7)
        point, direction, distance = point_along_route([[2, 2], [2, 2]], 10)
        np.testing.assert_array_equal(point, [2, 2])
        self.assertTrue(np.isfinite(direction).all())
        self.assertEqual(distance, 0)

    def test_execution_samples_have_required_body_clearance(self):
        planner = PathPlanner()
        route = planner.run()
        total = planner.best_metrics["distance"]
        world = planner.world
        for distance in np.linspace(0, total, 1000):
            point, _, _ = point_along_route(route, distance)
            gap = np.linalg.norm(point - world.obstacles[:, :2], axis=1)
            gap -= world.obstacles[:, 2] + world.robot_radius
            self.assertGreaterEqual(gap.min(), world.margin - 1e-8)


class SimulatorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pygame
        pygame.display.init()
        pygame.font.init()

    @classmethod
    def tearDownClass(cls):
        import pygame
        pygame.quit()

    def test_search_pause_step_drive_replay_reset_resize_and_export(self):
        import pygame
        from simulator import Simulator, export_result
        app = Simulator(Settings(iterations=350))
        app.toggle_start_pause()
        app.update(0.1)
        app.toggle_start_pause()
        before = app.planner.swarm.iteration
        app.update(0.1)
        self.assertEqual(app.planner.swarm.iteration, before)
        app.single_step()
        self.assertEqual(app.planner.swarm.iteration, before + 1)
        app.planner.run()
        app.finish_search()
        self.assertEqual(app.phase, "planned")
        app.draw()
        app.drive()
        for _ in range(120):
            app.update(0.1)
        self.assertEqual(app.phase, "complete")
        np.testing.assert_allclose(app.robot_point, app.planner.world.goal)
        app.draw()
        app.drive()
        self.assertEqual(app.phase, "driving")
        app.toggle_start_pause()
        point = app.robot_point.copy()
        app.update(0.1)
        np.testing.assert_array_equal(app.robot_point, point)
        app.screen = pygame.display.set_mode((900, 650), pygame.RESIZABLE)
        app.draw()
        with tempfile.TemporaryDirectory() as directory:
            result = export_result(app.planner, directory)
            report = json.loads((result / "route.json").read_text(encoding="utf-8"))
            self.assertEqual(report["first_safe"]["iteration"], 5)
            np.testing.assert_array_equal(report["first_safe"]["route"], app.planner.first_safe.route)
            self.assertTrue((result / "convergence.csv").exists())
        app.reset()
        self.assertEqual(app.phase, "ready")
        self.assertEqual(app.planner.swarm.iteration, 0)
        self.assertIsNone(app.planner.first_safe)

    def test_seven_waypoint_drive_reaches_goal_and_replays(self):
        from simulator import Simulator, MINT, REMAINING
        app = Simulator(Settings(seed=1, waypoints=7), autoplay=True)
        app.planner.run()
        app.finish_search()
        self.assertEqual(app.phase, "driving")
        for _ in range(50):
            app.update(0.1)
        app.draw()
        # Sample inside the first and last segments, away from markers and labels.
        for segment, color in ((0, MINT), (-2, REMAINING)):
            position = (app.execution_route[segment] + app.execution_route[segment + 1]) / 2
            self.assertEqual(app.canvas.get_at(app.xy(position))[:3], color)
        for _ in range(100):
            app.update(0.1)
        self.assertEqual(app.phase, "complete")
        np.testing.assert_array_equal(app.robot_point, app.planner.world.goal)
        self.assertEqual(app.travelled, app.execution_distances[-1])
        app.activate("drive")
        self.assertEqual(app.phase, "driving")
        self.assertEqual(app.travelled, 0)
        np.testing.assert_array_equal(app.robot_point, app.planner.world.start)

    def test_comparison_toggle_and_convergence_views(self):
        import pygame
        from simulator import Simulator
        app = Simulator(Settings())
        app.single_step()
        app.activate("recent")
        app.draw()  # A constant-fitness window with no safe route yet.
        app.planner.run()
        app.finish_search()
        app.screen = pygame.display.set_mode((640, 400), pygame.RESIZABLE)
        for name in ("full", "compare"):
            x, y = app.buttons[name].center
            app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x // 2, y // 2), button=1))
        self.assertFalse(app.show_first_safe)
        self.assertFalse(app.recent_chart)
        with patch.object(app, "text") as labels:
            app.draw_graph()
            self.assertIn("First safe · 5", [call.args[0] for call in labels.call_args_list])
        for key in (pygame.K_f, pygame.K_z):
            app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=key))
        self.assertTrue(app.show_first_safe)
        self.assertTrue(app.recent_chart)
        with patch.object(app, "text") as labels:
            app.draw_graph()
            shown = [call.args[0] for call in labels.call_args_list]
            self.assertIn("300", shown)
            self.assertIn("350", shown)
            self.assertNotIn("First safe · 5", shown)

    def test_unsafe_best_route_is_not_executed(self):
        from simulator import Simulator
        app = Simulator(Settings())
        # Force gbest onto a straight line through the obstacles.
        world = app.planner.world
        t = np.linspace(0, 1, app.settings.waypoints + 2)[1:-1, None]
        app.planner.swarm.gbest = (world.start + t * (world.goal-world.start)).ravel()
        app.finish_search()
        self.assertEqual(app.phase, "failed")
        app.drive()
        self.assertIsNone(app.execution_route)
        np.testing.assert_array_equal(app.robot_point, world.start)


if __name__ == "__main__":
    unittest.main(verbosity=2)
