"""Validation-only hyperparameter search for DQN and Double DQN.

Run in the project directory:
    python deep_hyperparameter_tuning.py --quick
    python deep_hyperparameter_tuning.py

The original tabular tuning file provides the simulator configuration.
The search uses periodic workloads at the original startup delay (1).
No held-out test traces are used to select parameters.
"""

import argparse
import json
import time
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from deep_rl_agents import DeepConfig, DQNAgent, DoubleDQNAgent, train_dqn, evaluate_deep
from environment import Config
from experiments import write_csv
from workloads import generate_workload


def tune_deep(params_path, quick=False, threads=1):
    torch.set_num_threads(threads)

    # Reuse the simulator settings recorded by the full tabular tuning run
    original = json.loads(Path(params_path).read_text(encoding="utf-8"))
    if original.get("quick_mode"):
        raise ValueError("Use the original full results/tuning/best_params.json.")
    config = Config(**original["environment_config"])
    kind = original["workload"]
    steps = original["steps"]

    # Keep the search on periodic traffic with one-step startup delay
    if kind != "periodic" or config.startup_delay != 1:
        raise ValueError("Expected original periodic tuning at startup delay 1.")

    # A practical grid: six candidate settings for each deep algorithm
    # Quick mode tests one setting per algorithm with a smaller run budget
    lr_grid = (0.0001, 0.0003, 0.001) if not quick else (0.001,)
    gamma_grid = (0.90, 0.99) if not quick else (0.90,)
    seeds = (42, 43) if not quick else (42,)
    episodes = 300 if not quick else 5
    validation_count = 20 if not quick else 3

    # Use a separate seed range for the validation traces
    validation_start = 20000

    # Test every learning-rate and discount-factor pair for both algorithms
    combinations = list(product(lr_grid, gamma_grid))
    algorithms = (("DQN", DQNAgent), ("Double DQN", DoubleDQNAgent))

    # Same validation workload traces for each algorithm, seed, and candidate
    validation = [
        (validation_start + i, generate_workload(kind, steps=steps, seed=validation_start + i))
        for i in range(validation_count)
    ]

    # Save quick-mode outputs separately from full search outputs
    directory = Path("results") / ("deep_tuning_smoke" if quick else "deep_tuning")
    directory.mkdir(parents=True, exist_ok=True)

    # Track per-candidate summaries, per-seed runs, and individual validation traces
    summaries, detail_runs, validation_runs = [], [], []
    best = {}

    # Track progress across both algorithms and record the search start time
    candidate_number = 0
    total_candidates = len(combinations) * len(algorithms)
    start_time = time.perf_counter()

    for name, agent_class in algorithms:
        for learning_rate, gamma in combinations:
            candidate_number += 1

            # Override only the hyperparameters in the grid during the full search
            hp_kw = {"learning_rate": learning_rate, "gamma": gamma}
            if quick:
                # Let short runs reach replay training and target-network updates sooner
                hp_kw.update(batch_size=32, learning_starts=32, target_sync_updates=10)
            hp = DeepConfig(**hp_kw)

            # Show the candidate being trained and collect its runs across seeds
            print(f"\n[{candidate_number}/{total_candidates}] {name} | "
                  f"lr={learning_rate} | gamma={gamma}", flush=True)
            runs = []

            for index, seed in enumerate(seeds):
                print(f"  Training seed={seed}, episodes={episodes}...", flush=True)
                start_run = time.perf_counter()

                # Start with a fresh network and replay buffer for this seed
                agent = agent_class(config, hp, seed=seed)

                # Reuse the same training trace ranges across candidates and algorithms
                agent, rewards = train_dqn(
                    num_episodes=episodes, steps=steps, kind=kind,
                    config=config, agent=agent, seed_start=index * 1000,
                    verbose=not quick,
                )

                # Evaluate the trained policy greedily on every shared validation trace
                scores = []
                for validation_seed, workload in validation:
                    m = evaluate_deep(agent, workload, config)
                    scores.append(m)

                    # Preserve the trace seed and metrics for this individual evaluation
                    validation_runs.append({
                        "algorithm": name, "learning_rate": learning_rate,
                        "gamma": gamma, "agent_seed": seed,
                        "workload_seed": validation_seed, **m,
                    })

                # Summarize this seed's validation performance and training diagnostics
                run = {
                    "algorithm": name,
                    "learning_rate": learning_rate,
                    "gamma": gamma,
                    "agent_seed": seed,
                    "training_episodes": episodes,
                    "gradient_updates": agent.gradient_updates,
                    "validation_cost": float(np.mean([m["total_cost"] for m in scores])),
                    "validation_queue": float(np.mean([m["average_queue"] for m in scores])),
                    "validation_completion_rate": float(np.mean([m["completion_rate"] for m in scores])),
                    "mean_last_training_reward": float(np.mean(rewards[-100:])),
                    "duration_seconds": time.perf_counter() - start_run,
                }
                runs.append(run)
                detail_runs.append(run)

                # Report this run and persist all records collected so far
                print(f"    Validation cost={run['validation_cost']:.2f} | "
                      f"queue={run['validation_queue']:.2f} | "
                      f"elapsed={run['duration_seconds']:.1f}s", flush=True)
                write_csv(directory / "training_runs.csv", detail_runs)
                write_csv(directory / "validation_runs.csv", validation_runs)

            # Average the seed-level scores and report how cost varies across seeds
            mean_cost = float(np.mean([r["validation_cost"] for r in runs]))
            row = {
                "algorithm": name, "learning_rate": learning_rate, "gamma": gamma,
                "training_episodes": episodes, "training_runs": len(seeds),
                "mean_validation_cost": mean_cost,
                "std_validation_cost_across_seeds": float(np.std(
                    [r["validation_cost"] for r in runs]
                )),
                "mean_validation_queue": float(np.mean([r["validation_queue"] for r in runs])),
                "mean_validation_completion_rate": float(np.mean(
                    [r["validation_completion_rate"] for r in runs]
                )),
            }
            summaries.append(row)
            print(f"  Mean validation cost={mean_cost:.2f}", flush=True)

            # Select settings independently for each algorithm by mean validation cost
            if name not in best or mean_cost < best[name]["mean_validation_cost"]:
                best[name] = {**row, "params": asdict(hp)}

            # Keep partial records even if a later candidate takes a long time
            write_csv(directory / "grid_results.csv", summaries)

            # Store the settings, seed ranges, current best candidates, and completion status
            metadata = {
                "quick_mode": quick,
                "complete": candidate_number == total_candidates,
                "completed_candidates": candidate_number,
                "total_candidates": total_candidates,
                "workload": kind,
                "environment_config": asdict(config),
                "steps": steps,
                "training_episodes": episodes,
                "agent_seeds": list(seeds),
                "training_seed_starts": [index * 1000 for index in range(len(seeds))],
                "validation_seed_start": validation_start,
                "validation_workloads": validation_count,
                "grid": {"learning_rate": list(lr_grid), "gamma": list(gamma_grid)},
                "selection_metric": "mean_validation_cost",
                "best": best,
            }
            (directory / "best_params.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

    # Print each selected configuration and the total elapsed time
    print("\n===== BEST DEEP RL PARAMETERS =====")
    for name, row in best.items():
        print(f"{name:12} | lr={row['learning_rate']} | gamma={row['gamma']} | "
              f"validation cost={row['mean_validation_cost']:.2f}")
    print(f"Total elapsed: {(time.perf_counter() - start_time) / 60:.2f} minutes")
    print(f"Results saved to: {directory}")
    return best


if __name__ == "__main__":
    # Read the tabular tuning file path, search mode, and thread count
    parser = argparse.ArgumentParser(description="Validation-only tuning for DQN and Double DQN")
    parser.add_argument("--params", default="results/tuning/best_params.json")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for PyTorch")
    args = parser.parse_args()

    # Reject invalid thread counts before starting the search
    if args.threads < 1:
        parser.error("--threads must be positive")
    tune_deep(args.params, quick=args.quick, threads=args.threads)