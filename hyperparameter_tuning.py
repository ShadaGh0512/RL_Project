"""
Compares hyperparameter combinations for Q-Learning and SARSA
using reproducible training runs and independent validation workloads.
"""

import argparse
import csv
import io
import json
from contextlib import redirect_stdout
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from environment import Config
from q_learning import QLearningAgent, train_q_learning, evaluate_agent
from sarsa import SARSAAgent, train_sarsa


def run_grid_search(quick=False):
    # Keep the environment and reward function identical for all candidates.
    config = Config(initial_servers=3, startup_delay=1)
    kind = "periodic"
    steps = 200

    # The quick mode checks the pipeline, not algorithm performance.
    episodes = 5 if quick else 1000
    validation_episodes = 2 if quick else 20
    agent_seeds = (42,) if quick else (42, 43, 44)
    validation_seed_start = 20000

    combinations = list(product(
        (0.05, 0.1, 0.2),
        (0.90, 0.95, 0.99),
        (0.99, 0.995, 0.999)
    ))
    if quick:
        combinations = [(0.1, 0.95, 0.995)]

    algorithms = (
        ("Q-Learning", QLearningAgent, train_q_learning),
        ("SARSA", SARSAAgent, train_sarsa),
    )

    # Store validation results separately from the final test results.
    output_dir = Path("results") / ("tuning_smoke" if quick else "tuning")
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_names = ("total_cost", "total_reward", "average_queue",
                    "final_queue", "scaling_events")
    param_names = ("algorithm", "alpha", "gamma", "epsilon_decay")
    detail_fields = list(param_names) + [
        "agent_seed", "training_seed_start"
    ] + list(metric_names)
    summary_fields = list(param_names) + [
        "mean_" + name for name in metric_names
    ] + ["std_cost_across_runs"]

    best = {}
    count = 0
    total = len(algorithms) * len(combinations)

    with (output_dir / "validation_runs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as detail_file, (output_dir / "grid_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as summary_file:
        details = csv.DictWriter(detail_file, fieldnames=detail_fields)
        summary = csv.DictWriter(summary_file, fieldnames=summary_fields)
        details.writeheader()
        summary.writeheader()

        for name, agent_class, train in algorithms:
            for alpha, gamma, decay in combinations:
                params = {
                    "algorithm": name,
                    "alpha": alpha,
                    "gamma": gamma,
                    "epsilon_decay": decay,
                }
                runs = []

                for index, seed in enumerate(agent_seeds):
                    # New Q-table for every independent training run.
                    agent = agent_class(
                        alpha=alpha, gamma=gamma,
                        epsilon=1.0, epsilon_min=0.05,
                        epsilon_decay=decay, seed=seed
                    )

                    # Same training traces for matching runs across candidates.
                    train_seed_start = index * 1000
                    with redirect_stdout(io.StringIO()):
                        agent, _ = train(
                            num_episodes=episodes, steps=steps,
                            kind=kind, config=config, agent=agent,
                            seed_start=train_seed_start
                        )

                    # Evaluate without epsilon exploration or Q-value updates.
                    # Fix tie-breaking randomness for comparable validation.
                    agent.rng.seed(9000 + index)
                    metrics = evaluate_agent(
                        agent, num_episodes=validation_episodes,
                        steps=steps, kind=kind, config=config,
                        seed_start=validation_seed_start
                    )
                    runs.append(metrics)

                    details.writerow({
                        **params, "agent_seed": seed,
                        "training_seed_start": train_seed_start,
                        **{key: metrics[key] for key in metric_names}
                    })
                    detail_file.flush()

                row = {
                    **params,
                    **{
                        "mean_" + key: float(np.mean([r[key] for r in runs]))
                        for key in metric_names
                    },
                    "std_cost_across_runs": float(np.std(
                        [r["total_cost"] for r in runs]
                    ))
                }
                summary.writerow(row)
                summary_file.flush()

                # Select solely by the mean validation total cost.
                if name not in best or row["mean_total_cost"] < best[name]["mean_total_cost"]:
                    best[name] = row

                count += 1
                print(
                    f"[{count}/{total}] {name} | alpha={alpha} | "
                    f"gamma={gamma} | decay={decay} | "
                    f"Validation cost={row['mean_total_cost']:.2f}",
                    flush=True
                )

    metadata = {
        "quick_mode": quick, "workload": kind, "steps": steps,
        "training_episodes": episodes, "agent_seeds": list(agent_seeds),
        "validation_episodes": validation_episodes,
        "validation_seed_start": validation_seed_start,
        "selection_metric": "mean_total_cost",
        "environment_config": asdict(config),
        "best": best
    }

    (output_dir / "best_params.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\n===== BEST VALIDATION PARAMETERS =====")
    for name, row in best.items():
        print(
            f"{name}: alpha={row['alpha']}, gamma={row['gamma']}, "
            f"epsilon_decay={row['epsilon_decay']}, "
            f"validation cost={row['mean_total_cost']:.2f}"
        )

    print(f"\nResults saved to: {output_dir}")
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Run a small pipeline smoke test.")
    args = parser.parse_args()
    run_grid_search(quick=args.quick)
