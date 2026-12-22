"""Measure the effect of server startup delay on cloud autoscaling.

Requires the project modules, and results/tuning/best_params.json.
Run from the project root: python startup_delay_experiment.py
Quick integration check: python startup_delay_experiment.py --quick
"""

import argparse
import io
import json
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path

from controllers import FixedCapacityController, ThresholdController, run_simulation
from environment import Config
from experiments import collect_metrics, evaluate_rl, summarize, tune_baselines, write_csv
from q_learning import QLearningAgent, train_q_learning
from sarsa import SARSAAgent, train_sarsa
from workloads import generate_workload

# Test four startup delays across each of the three traffic patterns
DELAYS = (0, 1, 2, 4)
SCENARIOS = ("steady", "periodic", "bursty")

# Pair each learning algorithm with its agent class and training function
ALGORITHMS = (
    ("Q-Learning", QLearningAgent, train_q_learning),
    ("SARSA", SARSAAgent, train_sarsa),
)


def run_startup_delay_experiment(params_path, quick=False):
    # Read the environment and selected learning settings from the tuning run
    selected = json.loads(Path(params_path).read_text(encoding="utf-8"))

    # Require settings from full tuning when running the full experiment
    if selected.get("quick_mode") and not quick:
        raise ValueError("Use the full results/tuning/best_params.json file.")

    # Use fewer episodes, seeds, and traces for the quick integration check
    base_config = Config(**selected["environment_config"])
    steps = selected["steps"]
    episodes = 10 if quick else selected["training_episodes"]
    agent_seeds = (42,) if quick else (42, 43, 44)
    validation_count = 2 if quick else 20
    test_count = 3 if quick else 30

    # Keep validation and held-out test traces in separate seed ranges
    validation_start = 20000
    test_start = 32000

    # Identical validation and new held-out test traces for every delay
    validation = {
        scenario: [
            generate_workload(scenario, steps=steps, seed=validation_start + i)
            for i in range(validation_count)
        ]
        for scenario in SCENARIOS
    }

    # Keep each test seed with its trace so results can be paired later
    test = {
        scenario: [
            (test_start + i, generate_workload(scenario, steps=steps, seed=test_start + i))
            for i in range(test_count)
        ]
        for scenario in SCENARIOS
    }

    # Store quick and full results in separate directories
    out = Path("results") / ("startup_delay_smoke" if quick else "startup_delay")
    models = out / "models"
    models.mkdir(parents=True, exist_ok=True)

    # Collect per-trace tests, aggregate summaries, training rewards, and baseline settings
    all_runs = []
    all_summaries = []
    all_curves = []
    baseline_settings = {}

    for delay in DELAYS:
        # Vary only server startup delay; keep the other environment parameters fixed
        config = replace(base_config, startup_delay=delay)

        delay_runs = []
        baseline_settings[str(delay)] = {}

        for scenario in SCENARIOS:
            print(f"\n===== DELAY={delay} | {scenario.upper()} =====", flush=True)

            # Re-tune both baselines on validation data for each delay and scenario
            n, threshold_params, fixed_val, threshold_val = tune_baselines(
                config, validation[scenario]
            )

            # Start the fixed controller at its selected capacity for the whole episode
            fixed_config = replace(config, initial_servers=n)
            baseline_settings[str(delay)][scenario] = {
                "fixed_initial_servers": n,
                "threshold": threshold_params,
                "fixed_validation_cost": fixed_val,
                "threshold_validation_cost": threshold_val,
            }
            print(f"Fixed capacity: {n} | Threshold: {threshold_params}", flush=True)

            # Replay each held-out trace with both validation-selected baselines
            for test_seed, workload in test[scenario]:
                for name, controller, cfg in (
                    ("Fixed Capacity", FixedCapacityController(), fixed_config),
                    ("Threshold-Based", ThresholdController(**threshold_params), config),
                ):
                    metrics = collect_metrics(run_simulation(controller, workload, cfg)["summary"])
                    delay_runs.append({
                        "scenario": scenario,
                        "algorithm": name,
                        "agent_seed": "baseline",
                        "workload_seed": test_seed,
                        **metrics,
                    })

            for name, agent_class, train in ALGORITHMS:
                # Reuse the selected learning settings across all delays and scenarios
                params = selected["best"][name]
                for index, seed in enumerate(agent_seeds):
                    print(f"Training {name}, seed={seed}...", flush=True)
                    # Fresh Q-table, same learning settings and training seeds for every delay
                    agent = agent_class(
                        alpha=params["alpha"],
                        gamma=params["gamma"],
                        epsilon_decay=params["epsilon_decay"],
                        seed=seed,
                    )

                    # Train for this workload and delay using the corresponding training seed range
                    with redirect_stdout(io.StringIO()):
                        agent, rewards = train(
                            num_episodes=episodes,
                            steps=steps,
                            kind=scenario,
                            config=config,
                            agent=agent,
                            seed_start=4000 + index * 1000,
                        )

                    # Include the workload, delay, and seed in each model filename
                    model_name = name.lower().replace("-", "_")
                    agent.save(models / f"{model_name}_{scenario}_delay{delay}_seed{seed}.json")

                    # Record episode rewards
                    for ep, reward in enumerate(rewards, start=1):
                        all_curves.append({
                            "startup_delay": delay,
                            "scenario": scenario,
                            "algorithm": name,
                            "agent_seed": seed,
                            "episode": ep,
                            "reward": reward,
                        })

                    # Evaluate greedily on the same held-out traces used for both baselines
                    for test_seed, workload in test[scenario]:
                        metrics = evaluate_rl(
                            agent, workload, config,
                            tie_seed=100000 + test_seed + index * 1000,
                        )
                        delay_runs.append({
                            "scenario": scenario,
                            "algorithm": name,
                            "agent_seed": seed,
                            "workload_seed": test_seed,
                            **metrics,
                        })

        # Summarize separately for each delay
        all_runs.extend({"startup_delay": delay, **row} for row in delay_runs)
        all_summaries.extend({"startup_delay": delay, **row} for row in summarize(delay_runs))

        # Save incremental results after every complete delay
        write_csv(out / "test_runs.csv", all_runs)
        write_csv(out / "summary.csv", all_summaries)
        write_csv(out / "learning_curves.csv", all_curves)

        # Record completed conditions, seed ranges, and settings for reproducibility
        metadata = {
            "quick_mode": quick,
            "completed_delays": list(DELAYS[:DELAYS.index(delay) + 1]),
            "requested_delays": list(DELAYS),
            "base_environment": asdict(base_config),
            "scenarios": list(SCENARIOS),
            "training_episodes": episodes,
            "steps": steps,
            "agent_seeds": list(agent_seeds),
            "training_seed_starts": [4000 + i * 1000 for i in range(len(agent_seeds))],
            "validation_seed_start": validation_start,
            "validation_workloads": validation_count,
            "test_seed_start": test_start,
            "test_workloads": test_count,
            "selected_rl_parameters": selected["best"],
            "baseline_parameters": baseline_settings,
            "protocol": (
                "Paired workload traces across controllers and delays; fresh RL "
                "training and validation-tuned baselines for each scenario and delay; "
                "RL hyperparameters held fixed across delays."
            ),
        }
        (out / "experiment_config.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    # Print a compact summary for each delay, workload, and controller
    print("\n===== STARTUP DELAY RESULTS =====")
    print(f"{'Delay':>5} {'Scenario':<10} {'Method':<18} {'Cost':>10} {'Queue':>9} {'Completed%':>11} {'Scales':>8}")
    for row in all_summaries:
        print(
            f"{row['startup_delay']:>5} {row['scenario']:<10} {row['algorithm']:<18} "
            f"{row['mean_total_cost']:>10.2f} {row['mean_average_queue']:>9.2f} "
            f"{row['mean_completion_rate']:>11.4f} {row['mean_scaling_events']:>8.2f}"
        )
    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    # Read the tuning file path and whether to run the smaller integration check
    parser = argparse.ArgumentParser(description="Evaluate sensitivity to server startup delay.")
    parser.add_argument("--params", default="results/tuning/best_params.json")
    parser.add_argument("--quick", action="store_true", help="Run a short integration check.")
    args = parser.parse_args()
    run_startup_delay_experiment(args.params, quick=args.quick)