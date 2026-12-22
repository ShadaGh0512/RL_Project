"""Compare six autoscaling controllers on new paired test traces.

Two cases: delay=1 / 1,000 training episodes and delay=4 / 3,000 episodes.
Each case includes steady, periodic and bursty workloads; every learned controller
uses the same three training seeds and training workload ranges in that case.

The full experiment reuses the trained Q-Learning/SARSA checkpoints from
results/comparison and results/training_budget, and the corresponding
validation-tuned baselines. Only the new deep agents are trained.
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

# Reuse the baseline controllers, experiment metrics, and agent implementations
from controllers import FixedCapacityController, ThresholdController, run_simulation
from deep_rl_agents import (
    DeepConfig, DQNAgent, DoubleDQNAgent, train_dqn, evaluate_deep,
)
from environment import Config
from experiments import collect_metrics, evaluate_rl, summarize, tune_baselines, write_csv
from q_learning import QLearningAgent, train_q_learning
from sarsa import SARSAAgent, train_sarsa
from workloads import generate_workload


# Compare steady, periodic and bursty traffic in each experiment case
SCENARIOS = ("steady", "periodic", "bursty")
# Pair the tabular algorithm labels with their classes and training functions
TABULAR = (
    ("Q-Learning", QLearningAgent, train_q_learning),
    ("SARSA", SARSAAgent, train_sarsa),
)
# Pair the deep algorithm labels with their corresponding agent classes
DEEP = (("DQN", DQNAgent), ("Double DQN", DoubleDQNAgent))


def read_json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required experiment file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def previous_case(delay, expected_config, steps):
    """Resolve the exact previous case and reject incompatible metadata."""
    # Resolve earlier tabular outputs for the requested delay
    root = Path("results") / ("comparison" if delay == 1 else "training_budget")
    # Read the earlier experiment configuration before trusting its checkpoints
    meta = read_json(root / "experiment_config.json")
    # Reject quick-mode results when reusing checkpoints for the full comparison
    if meta.get("quick_mode"):
        raise ValueError(f"{root} contains quick-mode results.")
    # Verify the simulator configuration and episode length match this case
    if Config(**meta["environment"]) != expected_config or meta["steps"] != steps:
        raise ValueError(f"{root} environment/step count does not match the new experiment.")
    # Require the same three tabular training seeds used in the full protocol
    seeds = tuple(meta["agent_seeds"])
    if seeds != (42, 43, 44):
        raise ValueError(f"Expected the same three seeds in {root}.")

    # Resolve the training budget and seed ranges for the original comparison
    if delay == 1:
        budget = int(meta["training_episodes"])
        start = int(meta["training_seed_start"])
        starts = {seed: start + i * 1000 for i, seed in enumerate(seeds)}
        if budget != 1000:
            raise ValueError(f"Expected 1,000 training episodes in {root}.")
    else:
        # For delay four, use the larger checkpoint from the training-budget experiment
        budget = 3000
        if budget not in meta["training_budgets"]:
            raise ValueError(f"Missing the 3,000-episode checkpoint in {root}.")
        starts = {seed: int(meta["training_seed_starts"][str(seed)]) for seed in seeds}

    # Index each required checkpoint by workload, algorithm, and training seed
    paths = {}
    for scenario in SCENARIOS:
        for name, _, _ in TABULAR:
            prefix = name.lower().replace("-", "_")
            for seed in seeds:
                # Only the training-budget checkpoint filenames include the episode count
                suffix = f"_ep{budget}" if delay == 4 else ""
                p = root / "models" / f"{prefix}_{scenario}_seed{seed}{suffix}.json"
                if not p.is_file():
                    raise FileNotFoundError(f"Missing previous checkpoint: {p}")

                # Check the saved model settings against the earlier experiment metadata
                ckpt = read_json(p)
                selected = meta["selected_rl_parameters"][name]
                for key in ("alpha", "gamma", "epsilon_decay"):
                    if abs(float(ckpt[key]) - float(selected[key])) > 1e-12:
                        raise ValueError(f"Checkpoint hyperparameters differ from metadata: {p}")
                # Keep the verified model path for later loading
                paths[(scenario, name, seed)] = p

    return root, budget, seeds, starts, meta["baseline_parameters"], paths


def run_comparison(quick=False, delay=None, threads=1):
    torch.set_num_threads(threads)
    start_time = time.perf_counter()
    # Load the full tabular tuning settings that define the original setup
    original = read_json("results/tuning/best_params.json")
    if original.get("quick_mode"):
        raise ValueError("Full original tuning results are required.")

    # Prefer full deep tuning settings. Quick mode can fall back to smoke results
    deep_path = Path("results/deep_tuning/best_params.json")
    if quick and not deep_path.is_file():
        deep_path = Path("results/deep_tuning_smoke/best_params.json")
    
    # Require a completed deep search and full results for a full comparison
    selected = read_json(deep_path)
    if not selected.get("complete") or (selected.get("quick_mode") and not quick):
        raise ValueError("Finish the full deep hyperparameter search first.")

    # Confirm the deep and tabular tuning runs used matching simulator settings
    base_config = Config(**original["environment_config"])
    if Config(**selected["environment_config"]) != base_config:
        raise ValueError("Deep and tabular tuning environment settings differ.")
    steps = int(original["steps"])
    if int(selected["steps"]) != steps:
        raise ValueError("Deep and tabular tuning step counts differ.")

    # Run both cases unless the caller requested one delay
    delays = (1, 4) if delay is None else (delay,)
    test_count = 3 if quick else 30

    # Use a fresh test seed range for this six-controller comparison
    test_start = 35000
    # Fully fresh held-out workloads, shared by every policy in a scenario/case
    test = {
        scenario: [
            (test_start + i, generate_workload(scenario, steps=steps, seed=test_start + i))
            for i in range(test_count)
        ]
        for scenario in SCENARIOS
    }

    # Separate quick outputs and optional single-delay runs from full outputs
    suffix = "_smoke" if quick else ""
    if delay is not None:
        suffix += f"_delay{delay}"
    # Create the output location and a directory for deep checkpoints
    out = Path("results") / f"deep_comparison{suffix}"
    model_dir = out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Validate the prerequisite tabular checkpoints before starting deep training
    case_data = {}
    for d in delays:
        config = replace(base_config, startup_delay=d)

        if quick:
            case_data[d] = (None, 10 if d == 1 else 30, (42,), {42: 4000}, {}, {})
        else:
            case_data[d] = previous_case(d, config, steps)

    # Collect test results, summaries, deep learning curves, and training timings
    all_test, all_summary, all_learning, timing = [], [], [], []
    # Track completed workload-and-delay cases for incremental progress saving
    case_metadata = []

    for d in delays:
        config = replace(base_config, startup_delay=d)
        # Read the verified budget, seeds, baseline settings, and checkpoint paths
        root, budget, seeds, starts, baseline_params, paths = case_data[d]
        print(f"\n===== DELAY={d} | TRAINING BUDGET={budget} =====", flush=True)

        for scenario in SCENARIOS:
            print(f"\n--- {scenario.upper()} ---", flush=True)
            # Start a fresh group of test records and learning curves for this case
            rows = []
            learning_rows = []

            # Collect one controller evaluation with its training seed and test trace seed
            def record(name, agent_seed, test_seed, metrics):
                rows.append({
                    "scenario": scenario, "algorithm": name,
                    "agent_seed": agent_seed, "workload_seed": test_seed,
                    **metrics,
                })

            # Use the short integration-check path when requested
            if quick:
                validation = [
                    generate_workload(scenario, steps=steps, seed=20000 + i)
                    for i in range(2)
                ]
                n, threshold, fv, tv = tune_baselines(config, validation)
                settings = {
                    "fixed_initial_servers": n, "threshold": threshold,
                    "fixed_validation_cost": fv, "threshold_validation_cost": tv,
                }
            else:
                # Reuse the earlier validation-selected baseline settings in the full run
                settings = baseline_params[scenario]
            # Give the fixed baseline its selected starting capacity for the entire episode
            fixed_cfg = replace(config, initial_servers=settings["fixed_initial_servers"])
            print(f"Baseline settings: {settings}", flush=True)

            # Every controller is tested against exactly the same traces
            for test_seed, workload in test[scenario]:
                for name, controller, cfg in (
                    ("Fixed Capacity", FixedCapacityController(), fixed_cfg),
                    ("Threshold-Based", ThresholdController(**settings["threshold"]), config),
                ):
                    record(name, "baseline", test_seed, collect_metrics(
                        run_simulation(controller, workload, cfg)["summary"]
                    ))

            # Evaluate both tabular algorithms with the matching case checkpoints
            for name, cls, train in TABULAR:
                for index, seed in enumerate(seeds):
             
                    if quick:
                        # Use the original selected settings for short fresh tabular training
                        p = original["best"][name]
                        agent = cls(alpha=p["alpha"], gamma=p["gamma"],
                                    epsilon_decay=p["epsilon_decay"], seed=seed)
                        agent, _ = train(num_episodes=budget, steps=steps, kind=scenario,
                                         config=config, agent=agent, seed_start=starts[seed])
                    else:
                        # Reuse the trained tabular checkpoint during the full experiment
                        agent = cls.load(paths[(scenario, name, seed)], seed=seed)
                    print(f"{name} seed={seed}: evaluation", flush=True)
                    for test_seed, workload in test[scenario]:
                        record(name, seed, test_seed, evaluate_rl(
                            agent, workload, config, tie_seed=100000 + test_seed + index * 1000
                        ))

            # Train each deep algorithm with its own validation-selected hyperparameters
            for name, cls in DEEP:
                hp_kw = dict(selected["best"][name]["params"])
                
                if quick:
                    hp_kw.update(batch_size=32, learning_starts=32, target_sync_updates=10)
                # Validate and construct the deep agent hyperparameters
                hp = DeepConfig(**hp_kw)

                for seed in seeds:
                    print(f"Training {name}, seed={seed}, episodes={budget}...", flush=True)
                    # Measure the time to initialize, train, and save this deep agent
                    run_start = time.perf_counter()
                    # Start a fresh deep agent for this workload and training seed
                    agent = cls(config, hp, seed=seed)

                    # Use the same episode budget and training trace range as the tabular agents in this case
                    agent, rewards = train_dqn(
                        num_episodes=budget, steps=steps, kind=scenario,
                        config=config, agent=agent, seed_start=starts[seed], verbose=not quick
                    )

                    # Save a checkpoint identified by algorithm, workload, delay, seed, and budget
                    filename = name.lower().replace(" ", "_")
                    agent.save(model_dir / f"{filename}_{scenario}_delay{d}_seed{seed}_ep{budget}.pt")
                    # Record elapsed training time and the number of learning updates
                    elapsed = time.perf_counter() - run_start
                    print(f"  Trained in {elapsed:.1f}s; gradient updates={agent.gradient_updates}", flush=True)
                    # Save computation counts so the training effort can be inspected later
                    timing.append({
                        "startup_delay": d, "training_budget": budget, "scenario": scenario,
                        "algorithm": name, "agent_seed": seed,
                        "environment_steps": agent.environment_steps,
                        "gradient_updates": agent.gradient_updates, "training_seconds": elapsed,
                    })

                    # Record each deep agent’s episode rewards for learning-curve plots
                    for ep, reward in enumerate(rewards, start=1):
                        learning_rows.append({
                            "startup_delay": d, "training_budget": budget, "scenario": scenario,
                            "algorithm": name, "agent_seed": seed, "episode": ep, "reward": reward,
                        })

                    for test_seed, workload in test[scenario]:
                        # Evaluate the deep agent greedily on the same test traces as the other controllers
                        record(name, seed, test_seed, evaluate_deep(agent, workload, config))

            # Attach delay and budget labels before merging this case into the output records
            all_test.extend({"startup_delay": d, "training_budget": budget, **r} for r in rows)
            all_summary.extend({"startup_delay": d, "training_budget": budget, **r} for r in summarize(rows))
            all_learning.extend(learning_rows)
            # Record which simulator settings and tabular sources produced this case
            case_metadata.append({
                "startup_delay": d, "training_budget": budget, "scenario": scenario,
                "environment": asdict(config), "agent_seeds": list(seeds),
                "training_seed_starts": starts, "baseline_parameters": settings,
                "tabular_checkpoint_source": str(root) if root else "fresh quick training",
            })

            # Write the accumulated results after each completed scenario
            write_csv(out / "summary.csv", all_summary)
            write_csv(out / "test_runs.csv", all_test)
            write_csv(out / "deep_learning_curves.csv", all_learning)
            write_csv(out / "deep_training_runs.csv", timing)
            # Mark whether all requested cases are complete and record the comparison protocol
            metadata = {
                "quick_mode": quick, "complete": len(case_metadata) == len(delays) * len(SCENARIOS),
                "completed_cases": case_metadata, "requested_delays": list(delays), "steps": steps,
                "test_seed_start": test_start, "test_workloads": test_count,
                "deep_hyperparameters": selected["best"],
                "protocol": (
                    "Six controllers on identical held-out traces. All learned controllers have "
                    "the same training budget and workload ranges within each case. "
                    "Delay=1 and delay=4 use different budgets; this is not an isolated delay experiment."
                ),
            }
            (out / "experiment_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Print the final per-case comparison table and the total elapsed time
    print("\n===== DEEP RL COMPARATIVE RESULTS =====")
    print(f"{'Delay':>5} {'Episodes':>8} {'Scenario':<10} {'Method':<18} "
          f"{'Cost':>10} {'Queue':>9} {'Completed%':>11} {'Scales':>8}")
    for r in all_summary:
        print(
            f"{r['startup_delay']:>5} {r['training_budget']:>8} {r['scenario']:<10} {r['algorithm']:<18} "
            f"{r['mean_total_cost']:>10.2f} {r['mean_average_queue']:>9.2f} "
            f"{r['mean_completion_rate']:>11.4f} {r['mean_scaling_events']:>8.2f}"
        )
    print(f"\nTotal elapsed: {(time.perf_counter() - start_time) / 60:.2f} minutes")
    print(f"Results saved to: {out}")


if __name__ == "__main__":
    # Read whether to run a quick check, a single delay, or a chosen CPU thread count
    parser = argparse.ArgumentParser(description="Compare tabular and deep RL with two baselines")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--delay", type=int, choices=(1, 4), help="Run just this delay")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads used by PyTorch")
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be positive")
    
    # Launch the requested comparison
    run_comparison(quick=args.quick, delay=args.delay, threads=args.threads)