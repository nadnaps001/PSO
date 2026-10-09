"""Optional reproducible parameter comparison + Sphere/Rastrigin sanity checks.

Run: python experiments.py --seeds 20 --output experiments.csv
Only NumPy is required. Each row represents one independent run.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import numpy as np
from planner import Settings, PathPlanner, Swarm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--output", default="outputs/experiments.csv")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    base = Settings()
    variants = {
        "default": base,
        "constant_high_inertia": replace(base, w_start=0.9, w_end=0.9),
        "constant_low_inertia": replace(base, w_start=0.35, w_end=0.35),
        "personal_emphasis": replace(base, c1=2.2, c2=1.2),
        "social_emphasis": replace(base, c1=1.2, c2=2.2),
        "no_smoothness": replace(base, smoothness_weight=0.0),
    }
    fields = ["variant", "seed", "safe", "fitness", "distance", "smoothness",
              "clearance", "first_safe_iteration", "seconds"]
    rows = []
    for name, settings in variants.items():
        group = []
        for seed in range(args.seeds):
            planner = PathPlanner(settings=replace(settings, seed=seed))
            first_safe = 0 if planner.best_metrics["safe"] else None
            start = perf_counter()
            for _ in range(settings.iterations):
                planner.swarm.step()
                if first_safe is None and planner.best_metrics["safe"]:
                    first_safe = planner.swarm.iteration
            seconds = perf_counter() - start
            metrics = planner.best_metrics
            row = {"variant": name, "seed": seed, "safe": metrics["safe"],
                   "fitness": metrics["fitness"], "distance": metrics["distance"],
                   "smoothness": metrics["smoothness"], "clearance": metrics["clearance"],
                   "first_safe_iteration": first_safe, "seconds": seconds}
            rows.append(row)
            group.append(row)
        safe_rows = [r for r in group if r["safe"]]
        lengths = [r["distance"] for r in safe_rows]
        summary = f"{np.mean(lengths):.2f} +/- {np.std(lengths):.2f}" if lengths else "n/a"
        print(f"{name:24} safe {len(safe_rows):2}/{args.seeds} | length {summary}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}")

    functions = {
        "Sphere": lambda x: (x*x).sum(axis=1),
        "Rastrigin": lambda x: 20 + (x*x - 10*np.cos(2*np.pi*x)).sum(axis=1),
    }
    for name, objective in functions.items():
        swarm = Swarm(objective, [-5.12]*2, [5.12]*2, base)
        for _ in range(base.iterations):
            swarm.step()
        print(f"{name}: best position {swarm.gbest}, fitness {swarm.gbest_cost:.8g}")


if __name__ == "__main__":
    main()
