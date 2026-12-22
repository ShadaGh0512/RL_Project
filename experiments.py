"""
Runs comparative cloud autoscaling experiments, evaluates trained
agents and rule-based baselines on identical unseen workloads,
and saves reproducible results and trained models.
"""

import argparse
import csv
import io
import json
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np

from environment import CloudAutoscalingEnv, Config
from workloads import generate_workload
from controllers import FixedCapacityController, ThresholdController, run_simulation
from q_learning import QLearningAgent, train_q_learning
from sarsa import SARSAAgent, train_sarsa


METRICS = (
    "total_cost", "total_reward", "total_server_cost",
    "total_queue_cost", "total_scaling_cost", "average_queue",
    "max_queue", "final_queue", "completion_rate", "scaling_events"
)


def collect_metrics(summary):
    """Compute the same metrics for every controller."""
    
    # Use total arrivals as the denominator for completion percentage
    arrivals = summary["total_arrivals"]
    rate = 100 * summary["total_completed"] / arrivals if arrivals else 100.0
    
    # Copy simulator metrics and add the derived completion percentage
    return {**{key: summary[key] for key in METRICS if key != "completion_rate"},
            "completion_rate": rate}


def write_csv(path, rows):
    """Write a list of result records to a CSV file."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tune_baselines(config, validation_workloads):
    """Select fixed capacity and threshold settings using validation only."""
    fixed_candidates = []

    for n in range(config.min_servers, config.max_servers + 1):
        # Give this fixed baseline its candidate capacity for the entire episode
        fixed_config = replace(config, initial_servers=n)
        costs = [
            run_simulation(FixedCapacityController(), w, fixed_config)
            ["summary"]["total_cost"] for w in validation_workloads
        ]
        fixed_candidates.append((float(np.mean(costs)), n))

    # Choose the fixed capacity with the lowest mean validation cost
    fixed_cost, fixed_servers = min(fixed_candidates)

    # Search combinations of utilization and queue thresholds
    threshold_candidates = []

    
    for upper, lower, queue, patience, cooldown in product(
        (0.7, 0.8, 0.9),
        (0.2, 0.3, 0.4),
        (0, 10, 20),
        (1, 2, 3, 5),
        (0, 1, 2, 3)
    ):

        params = dict(upper_utilization=upper, lower_utilization=lower,
            queue_threshold=queue, low_patience=patience, cooldown_steps=cooldown)

        costs = [
            run_simulation(ThresholdController(**params), w, config)
            ["summary"]["total_cost"] for w in validation_workloads
        ]
        threshold_candidates.append((float(np.mean(costs)), params))

    threshold_cost, threshold_params = min(threshold_candidates,
                                           key=lambda item: item[0])
    return fixed_servers, threshold_params, fixed_cost, threshold_cost


def evaluate_rl(agent, workload, config, tie_seed):
    """Evaluate a greedy policy without modifying its Q-table."""
    agent.rng.seed(tie_seed)
    
    # Replay the supplied trace with the chosen simulator configuration
    env = CloudAutoscalingEnv(workload, config)
    env.reset()
    done = False
    while not done:
        
        # Choose greedily from the saved Q-table with exploration disabled
        action = agent.choose_action(env.tabular_state(), training=False)
        _, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return collect_metrics(env.summary())


def summarize(rows):
    """Average repeated RL evaluations per workload before computing spread."""
    output = []
    
    # Produce one summary row per workload pattern and algorithm
    groups = sorted({(r["scenario"], r["algorithm"]) for r in rows})
    for scenario, algorithm in groups:
        subset = [r for r in rows if (r["scenario"], r["algorithm"]) ==
                  (scenario, algorithm)]
        workload_ids = sorted({r["workload_seed"] for r in subset})
        
        # Average across training seeds on each trace before aggregating across traces
        per_workload = [
            {key: float(np.mean([r[key] for r in subset if r["workload_seed"] == seed]))
             for key in METRICS}
            for seed in workload_ids
        ]
        result = {"scenario": scenario, "algorithm": algorithm,
                  "test_workloads": len(workload_ids),
                  "training_runs": len({r["agent_seed"] for r in subset
                                        if r["agent_seed"] != "baseline"})}
        for key in METRICS:
            # Compute the mean and population standard deviation across trace-level averages
            values = [r[key] for r in per_workload]
            result["mean_" + key] = float(np.mean(values))
            result["std_" + key] = float(np.std(values))
        output.append(result)
    return output


def run_experiments(params_path, quick=False):
    """Train on each scenario and compare on new paired workload traces."""
    
    # Load the hyperparameters and simulator settings selected by the tuning script
    selected = json.loads(Path(params_path).read_text(encoding="utf-8"))
    if selected.get("quick_mode") and not quick:
        raise ValueError("Use best_params.json from the full tuning run.")

    # Rebuild the simulator configuration used for tuning
    config = Config(**selected["environment_config"])
    if selected["workload"] != "periodic":
        raise ValueError("Expected hyperparameters selected on periodic workloads.")

    # Use a smaller run in quick mode to check that the pipeline executes
    steps = selected["steps"]
    episodes = 10 if quick else selected["training_episodes"]
    agent_seeds = (42,) if quick else (42, 43, 44)
    validation_count = 2 if quick else 20
    test_count = 3 if quick else 30
    
    # Keep validation and test traces in separate seed ranges
    validation_seed_start = 20000
    test_seed_start = 30000

    out = Path("results") / ("comparison_smoke" if quick else "comparison")
    models = out / "models"
    models.mkdir(parents=True, exist_ok=True)

    # Collect per-trace metrics, per-episode rewards, and baseline settings separately
    rows, learning_rows = [], []
    baseline_configs = {}

    algorithms = (
        ("Q-Learning", QLearningAgent, train_q_learning),
        ("SARSA", SARSAAgent, train_sarsa)
    )

    for scenario in ("steady", "periodic", "bursty"):
        print(f"\n===== {scenario.upper()} =====", flush=True)
        
        # Build the traces used to choose baseline settings for this scenario
        validation = [
            generate_workload(scenario, steps=steps, seed=validation_seed_start + i)
            for i in range(validation_count)
        ]
        
        # Generate each held-out trace once and reuse it across all controllers
        test = [
            (test_seed_start + i,
             generate_workload(scenario, steps=steps, seed=test_seed_start + i))
            for i in range(test_count)
        ]

        # Stronger baselines: tune them without accessing final test data.
        n, threshold_params, fixed_val, threshold_val = tune_baselines(config, validation)
        fixed_config = replace(config, initial_servers=n)
        baseline_configs[scenario] = {
            "fixed_initial_servers": n, "threshold": threshold_params,
            "fixed_validation_cost": fixed_val,
            "threshold_validation_cost": threshold_val
        }
        print(f"Fixed capacity selected: {n} | Threshold: {threshold_params}", flush=True)

        # Replay the shared held-out traces with the configured controllers
        for test_seed, workload in test:
            for name, controller, cfg in (
                ("Fixed Capacity", FixedCapacityController(), fixed_config),
                ("Threshold-Based", ThresholdController(**threshold_params), config)
            ):
                metrics = collect_metrics(run_simulation(controller, workload, cfg)["summary"])
                rows.append({"scenario": scenario, "algorithm": name,
                             "agent_seed": "baseline", "workload_seed": test_seed,
                             **metrics})

        for name, agent_class, train in algorithms:
            # Read this algorithm’s validation-selected hyperparameters
            params = selected["best"][name]
            for index, seed in enumerate(agent_seeds):
                print(f"Training {name}, seed={seed}...", flush=True)
                agent = agent_class(alpha=params["alpha"], gamma=params["gamma"],
                                    epsilon_decay=params["epsilon_decay"], seed=seed)
                # Fresh training sequences, separate from tuning and testing.
                with redirect_stdout(io.StringIO()):
                    agent, rewards = train(
                        num_episodes=episodes, steps=steps, kind=scenario,
                        config=config, agent=agent, seed_start=4000 + index * 1000
                    )
                model_name = name.lower().replace("-", "_")
                agent.save(models / f"{model_name}_{scenario}_seed{seed}.json")
                for ep, reward in enumerate(rewards, start=1):
                    learning_rows.append({"scenario": scenario, "algorithm": name,
                                          "agent_seed": seed, "episode": ep,
                                          "reward": reward})
                for test_seed, workload in test:
                    # Evaluate the saved policy on the paired test trace with a reproducible tie seed
                    metrics = evaluate_rl(agent, workload, config,
                                          tie_seed=100000 + test_seed + index * 1000)
                    rows.append({"scenario": scenario, "algorithm": name,
                                 "agent_seed": seed, "workload_seed": test_seed,
                                 **metrics})

    summary = summarize(rows)
    write_csv(out / "test_runs.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "learning_curves.csv", learning_rows)

    # Record configuration and seed ranges so the comparison can be reproduced
    metadata = {
        "quick_mode": quick, "environment": asdict(config),
        "training_episodes": episodes, "steps": steps,
        "agent_seeds": list(agent_seeds), "training_seed_start": 4000,
        "validation_seed_start": validation_seed_start,
        "validation_workloads": validation_count,
        "test_seed_start": test_seed_start, "test_workloads": test_count,
        "selected_rl_parameters": selected["best"],
        "baseline_parameters": baseline_configs,
        "protocol": "Scenario-specific training; paired unseen test traces."
    }
    (out / "experiment_config.json").write_text(json.dumps(metadata, indent=2),
                                                encoding="utf-8")

    print("\n===== COMPARATIVE RESULTS =====")
    print(f"{'Scenario':<10} {'Method':<18} {'Cost':>10} {'Queue':>9} "
          f"{'Completed%':>11} {'Scales':>8}")
    for r in summary:
        print(f"{r['scenario']:<10} {r['algorithm']:<18} "
              f"{r['mean_total_cost']:>10.2f} {r['mean_average_queue']:>9.2f} "
              f"{r['mean_completion_rate']:>11.2f} {r['mean_scaling_events']:>8.2f}")
    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="results/tuning/best_params.json")
    parser.add_argument("--quick", action="store_true",
                        help="Check the pipeline on a tiny experiment.")
    args = parser.parse_args()
    run_experiments(args.params, quick=args.quick)
