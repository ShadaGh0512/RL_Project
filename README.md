# Cloud Server Auto-scaling

This project compares two reinforcement learning algorithms with two rule-based baselines for cloud server autoscaling. At each simulation step, a controller can add one server, remove one server, or keep the current capacity. The objective is to minimize the combined cost of provisioned servers, requests left waiting, and scaling actions.

The custom Python simulator uses reproducible synthetic traffic with steady, periodic, and bursty patterns. In the comparison experiment, each episode lasts 200 steps, the server pool supports 1–5 servers, and each active server can process up to 10 requests per step. A newly requested server starts serving one step after it is added. Requests that cannot be served carry over in the queue.

## Requirements

- Python 3.10 or newer
- NumPy for training, tuning, and evaluation
- Matplotlib with a desktop GUI backend for the interactive simulator

Open a terminal in the project folder, then install the dependencies:

```bash
python -m pip install numpy matplotlib
```

## Project files

| File | Purpose |
|---|---|
| `environment.py` | Implements the server pool, startup timers, request queue, scaling actions, rewards, and episode metrics. |
| `workloads.py` | Generates seeded steady, periodic, and bursty request traces. |
| `controllers.py` | Implements the fixed-capacity and threshold baselines and a shared episode runner. |
| `q_learning.py` | Implements the tabular Q-learning agent, training and evaluation, and saving and loading of checkpoints. |
| `sarsa.py` | Implements SARSA, which updates its Q-table using the next action selected during training. |
| `hyperparameter_tuning.py` | Searches learning rate, discount factor, and exploration decay separately for Q-learning and SARSA using periodic validation traces. |
| `experiments.py` | Trains fresh agents for each workload, tunes the baselines on validation traces, and evaluates all four controllers on the same held-out traces. |
| `simulator.py` | Opens the desktop demo for manual control, threshold control, Q-learning, and SARSA. |
| `README.md` | Explains setup, usage, and experiment outputs. |

Keep the Python files together in one folder.

## Run the full experiment

Run these commands in order from the project folder:

```bash
python hyperparameter_tuning.py
python experiments.py
```

1. **Tune the agents.** The first script tests 27 combinations per algorithm, with three seeds and 1,000 episodes per training run. It selects the settings with the lowest mean validation cost and writes `results/tuning/best_params.json`.
2. **Train and evaluate.** The second script reads that JSON file, trains three agents per algorithm for each workload pattern, and evaluates all four controllers on 30 shared held-out traces per pattern. Lower mean total cost is better.


## Open the desktop demo

After the full experiment has saved the model checkpoints, run:

```bash
python simulator.py
```

- **Mode** cycles through Manual, Threshold, Q-learning, and SARSA. The learned modes appear when their checkpoints exist for the current traffic pattern.
- **Traffic** cycles through periodic, steady, and bursty traffic. It starts a fresh episode and loads the corresponding controllers.
- **Run/Pause** controls timed playback. **Step** pauses playback and advances one step.
- **Add server** and **Remove server** each apply a scaling action and advance one step in Manual mode.
- **Reset** replays the current trace from step zero. The speed slider controls how long the window waits between steps.

The demo loads one trained checkpoint per algorithm and workload. Use the comparison CSVs for results across training seeds and test traces.

## Quick pipeline check

Use these commands for a short trial before running the full grid:

```bash
python hyperparameter_tuning.py --quick
python experiments.py --quick --params results/tuning_smoke/best_params.json
python simulator.py --results results/comparison_smoke
```

Quick mode uses a much smaller training and evaluation budget. Use the full experiment for results in the report or presentation.

## Generated results

| Output | Contents |
|---|---|
| `results/tuning/best_params.json` | Selected settings for both learning agents and the simulator configuration. |
| `results/tuning/grid_results.csv` | Mean validation metrics for each hyperparameter combination. |
| `results/tuning/validation_runs.csv` | Validation scores for individual training seeds. |
| `results/comparison/summary.csv` | Aggregate cost, queue, completion, and scaling metrics by controller and workload. Start here for the final comparison. |
| `results/comparison/test_runs.csv` | Detailed metrics for individual test traces and agents. |
| `results/comparison/learning_curves.csv` | Reward per training episode for plotting learning curves. |
| `results/comparison/experiment_config.json` | Simulator settings, seed ranges, and selected baseline parameters. |
| `results/comparison/models/` | Saved Q-learning and SARSA checkpoints by workload and training seed. |

Costs use simulated units. Average queue length counts requests waiting after service at each step and serves as a measure of congestion.
