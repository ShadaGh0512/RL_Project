"""Compare 1,000 and 3,000 training episodes at startup_delay=4.

Run from the project folder:
    python training_budget_experiment.py --quick
    python training_budget_experiment.py
Uses the project's expanded threshold grid and original RL hyperparameters.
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


def run_training_budget_experiment(params_path, quick=False):
    # Load the simulator settings and hyperparameters selected during tuning
    selected = json.loads(Path(params_path).read_text(encoding="utf-8"))
    if selected.get("quick_mode") and not quick:
        raise ValueError("Use the full tuning/best_params.json file.")

    # Fix startup delay at four steps so both checkpoints face the same environment
    config = replace(Config(**selected["environment_config"]), startup_delay=4)
    steps = selected["steps"]

    # Use a smaller training and evaluation budget for the quick integration check
    budgets = (10, 30) if quick else (1000, 3000)
    seeds = (42,) if quick else (42, 43, 44)
    scenarios = ("steady", "periodic", "bursty")
    validation_count = 2 if quick else 20
    test_count = 3 if quick else 30

    # Keep validation and held-out test workloads in distinct seed ranges
    validation_start = 20000
    test_start = 33000

    # Pair each algorithm label with its agent class and training function
    algorithms = (
        ("Q-Learning", QLearningAgent, train_q_learning),
        ("SARSA", SARSAAgent, train_sarsa),
    )

    # Store quick runs separately from full results and checkpoints
    out = Path("results") / ("training_budget_smoke" if quick else "training_budget")
    models = out / "models"
    models.mkdir(parents=True, exist_ok=True)

    # Separate training ranges for each seed; same ranges for both algorithms
    train_starts = {seed: 40000 + index * 10000 for index, seed in enumerate(seeds)}

    # Group test records by budget and track rewards throughout training
    budget_rows = {budget: [] for budget in budgets}
    learning_rows = []
    baseline_settings = {}

    def record(budget, scenario, algorithm, agent_seed, workload_seed, metrics):
        # Save one test result in the group for its checkpoint budget
        budget_rows[budget].append({
            "scenario": scenario,
            "algorithm": algorithm,
            "agent_seed": agent_seed,
            "workload_seed": workload_seed,
            **metrics,
        })

    for scenario in scenarios:
        print(f"\n===== {scenario.upper()} | STARTUP DELAY = 4 =====", flush=True)

        # Generate validation workloads and reuse each test trace across all controllers and budgets
        validation = [
            generate_workload(scenario, steps=steps, seed=validation_start + i)
            for i in range(validation_count)
        ]
        test = [
            (test_start + i, generate_workload(scenario, steps=steps, seed=test_start + i))
            for i in range(test_count)
        ]

        # Fit the two baseline controllers only on validation workloads
        n, threshold_params, fixed_val, threshold_val = tune_baselines(config, validation)

        # Start the fixed controller at its selected capacity and record both baseline settings
        fixed_config = replace(config, initial_servers=n)
        baseline_settings[scenario] = {
            "fixed_initial_servers": n,
            "threshold": threshold_params,
            "fixed_validation_cost": fixed_val,
            "threshold_validation_cost": threshold_val,
        }
        print(f"Fixed capacity: {n} | Threshold: {threshold_params}", flush=True)

        # Baselines do not train. Their identical results are included at both budgets
        # to make the comparison with each RL checkpoint easy to interpret
        for test_seed, workload in test:
            for name, controller, cfg in (
                ("Fixed Capacity", FixedCapacityController(), fixed_config),
                ("Threshold-Based", ThresholdController(**threshold_params), config),
            ):
                metrics = collect_metrics(run_simulation(controller, workload, cfg)["summary"])
                for budget in budgets:
                    record(budget, scenario, name, "baseline", test_seed, metrics)

        for name, agent_class, train in algorithms:
            # Reuse the same selected hyperparameters at both budgets
            params = selected["best"][name]
            for index, seed in enumerate(seeds):
                # Start one fresh agent per algorithm, scenario, and training seed
                agent = agent_class(
                    alpha=params["alpha"],
                    gamma=params["gamma"],
                    epsilon_decay=params["epsilon_decay"],
                    seed=seed,
                )
                completed = 0

                for budget in budgets:
                    print(f"{name}, seed={seed}: train episodes {completed + 1}-{budget}", flush=True)

                    # Continue the same agent, including its Q-table, epsilon, and RNG
                    with redirect_stdout(io.StringIO()):
                        agent, rewards = train(
                            num_episodes=budget - completed,
                            steps=steps,
                            kind=scenario,
                            config=config,
                            agent=agent,
                            seed_start=train_starts[seed] + completed,
                        )

                    # Keep episode numbers consecutive across the two training phases
                    for ep, reward in enumerate(rewards, start=completed + 1):
                        learning_rows.append({
                            "startup_delay": 4,
                            "scenario": scenario,
                            "algorithm": name,
                            "agent_seed": seed,
                            "episode": ep,
                            "reward": reward,
                        })

                    # Save a distinct checkpoint for this agent and episode budget
                    model_name = name.lower().replace("-", "_")
                    checkpoint = models / f"{model_name}_{scenario}_seed{seed}_ep{budget}.json"
                    agent.save(checkpoint)

                    # Evaluate a separate loaded copy: evaluate_rl reseeds its RNG
                    eval_agent = agent_class.load(checkpoint, seed=seed)

                    # Use matching traces and tie-breaking seeds at both checkpoints
                    for test_seed, workload in test:
                        metrics = evaluate_rl(
                            eval_agent, workload, config,
                            tie_seed=100000 + test_seed + index * 1000,
                        )
                        record(budget, scenario, name, seed, test_seed, metrics)

                    # Advance the cumulative episode count before training the next phase
                    completed = budget

    # Label each test row with its budget and summarize each budget separately
    all_runs = [
        {"training_budget": budget, "startup_delay": 4, **row}
        for budget in budgets for row in budget_rows[budget]
    ]
    summary = [
        {"training_budget": budget, "startup_delay": 4, **row}
        for budget in budgets for row in summarize(budget_rows[budget])
    ]

    # Write per-trace results, aggregate comparisons, and training rewards separately
    write_csv(out / "test_runs.csv", all_runs)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "learning_curves.csv", learning_rows)

    # Record the environment, seed ranges, controller settings, and comparison protocol
    metadata = {
        "quick_mode": quick,
        "environment": asdict(config),
        "training_budgets": list(budgets),
        "steps": steps,
        "scenarios": list(scenarios),
        "agent_seeds": list(seeds),
        "training_seed_starts": train_starts,
        "validation_seed_start": validation_start,
        "validation_workloads": validation_count,
        "test_seed_start": test_start,
        "test_workloads": test_count,
        "selected_rl_parameters": selected["best"],
        "baseline_parameters": baseline_settings,
        "protocol": (
            "Paired continuation from the smaller to the larger training budget. "
            "Same held-out workload traces and evaluation tie seeds at both checkpoints. "
            "Fresh, non-overlapping training ranges by seed. "
            "Baseline evaluations are independent of budget and repeated in the summary."
        ),
    }
    (out / "experiment_config.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    # Print the aggregate metrics by training budget, workload, and controller
    print("\n===== TRAINING BUDGET RESULTS =====")
    print(f"{'Episodes':>8} {'Scenario':<10} {'Method':<18} {'Cost':>10} {'Queue':>9} {'Completed%':>11} {'Scales':>8}")
    for row in summary:
        print(
            f"{row['training_budget']:>8} {row['scenario']:<10} {row['algorithm']:<18} "
            f"{row['mean_total_cost']:>10.2f} {row['mean_average_queue']:>9.2f} "
            f"{row['mean_completion_rate']:>11.4f} {row['mean_scaling_events']:>8.2f}"
        )
    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    # Read the tuning file path and select quick or full execution
    parser = argparse.ArgumentParser(description="Training budget sensitivity at delay=4.")
    parser.add_argument("--params", default="results/tuning/best_params.json")
    parser.add_argument("--quick", action="store_true", help="Run a short integration check.")
    args = parser.parse_args()
    run_training_budget_experiment(args.params, quick=args.quick)