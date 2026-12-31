# Cloud Server Auto-scaling

**Submitters: Tasneem Mrahel ID-213531411, Shada Ghanem ID-324122258**

**Project Report: [REPORT.pdf](REPORT.pdf)**

This project studies how reinforcement learning can control cloud server capacity while balancing server costs and request congestion. It compares six controllers: **Fixed Capacity, Threshold-Based, Q-Learning, SARSA, DQN, and Double DQN**.

At each simulation step, a controller can remove one active server, keep the current capacity, or request one additional server. The objective is to minimize the combined cost of provisioned servers, queued requests, and accepted scaling actions.

The project includes a custom simulator, reproducible synthetic workloads, validation-based hyperparameter tuning, held-out evaluation, startup-delay and training-budget experiments, a desktop demonstration, statistical analysis, and chart generation.

## Environment and workloads

The workload generator creates **steady, periodic, and bursty** request arrivals using seeded Poisson sampling. These are illustrative synthetic traces, not real cloud measurements. Workload values and server capacities are measured in **requests per simulation step**, not requests per second.

The standard comparison uses 200-step episodes, 1–5 servers, and a processing capacity of 10 requests per active server per step. Its startup delay is one step. Additional experiments investigate delays of 0, 1, 2, and 4 steps. Experiment metadata records the actual configuration used.

Each step activates ready servers, applies the scaling action, adds arrivals, serves requests up to active capacity, calculates costs, and advances startup timers. Requests not served remain queued. Pending servers are billed while starting. Actions that would exceed server limits have no effect.

The reward is:

```text
reward = -(server_cost + queue_cost + scaling_cost)
```

The environment's default cost weights are 1.0 per provisioned server per step, 0.2 per request remaining queued, and 0.5 per accepted scaling action. Costs use simulated units, not actual cloud prices. Average queue is an end-of-step backlog measure, not measured response time. Requests still waiting when an episode ends are reported as the final queue.

Controllers observe current server and queue information and the most recently observed arrivals, not future traffic. The tabular agents use discretized queue and demand values together with server counts and startup timers. The deep agents encode the same state information for neural networks. This compact representation is an approximation; hidden workload dynamics can make it partially observable.

## Requirements

- Python 3.10 or newer.
- NumPy for numerical operations and tabular agents.
- Matplotlib for charts and the desktop interface.
- PyTorch for DQN, Double DQN, and deep experiments.
- SciPy for statistical analysis.

From the project folder, install the dependencies:

```bash
python -m pip install numpy matplotlib torch scipy
```

The deep agents can run on CPU; a GPU is not required.

## Project files

| File | Purpose |
|---|---|
| `environment.py` | Server pool, startup timers, request queue, actions, reward, and episode metrics. |
| `workloads.py` | Seeded steady, periodic, and bursty request traces. |
| `controllers.py` | Fixed-capacity and threshold baselines, plus the shared simulation runner. |
| `q_learning.py` | Tabular Q-learning, training, evaluation, and JSON checkpoint saving/loading. |
| `sarsa.py` | Tabular SARSA, using the next action selected during training in its update. |
| `hyperparameter_tuning.py` | Validation-only search for Q-learning and SARSA settings. |
| `experiments.py` | Initial four-controller comparison, workload-specific training, baseline tuning, and held-out evaluation. |
| `startup_delay_experiment.py` | Retrains tabular agents and retunes baselines at startup delays 0, 1, 2, and 4. |
| `training_budget_experiment.py` | Compares 1,000 and 3,000 training episodes at startup delay 4 for all three workloads. |
| `deep_rl_agents.py` | State encoding, replay buffer, neural networks, DQN and Double DQN, training, evaluation, and checkpoints. |
| `deep_hyperparameter_tuning.py` | Validation-only learning-rate and discount-factor search for DQN and Double DQN. |
| `deep_rl_experiments.py` | Final six-controller comparison at delay 1 / 1,000 episodes and delay 4 / 3,000 episodes. |
| `simulator.py` | Interactive desktop demo with manual and automatic control, workload selection, and startup-delay selection. |
| `statistical_analysis.py` | Paired workload tests, separate training-seed analysis, multiple-comparison corrections, and descriptive statistics. |
| `generate_figures.py` | Generates 13 figures from saved results. |
| `README.md` | Setup, execution order, outputs, and interpretation notes. |
| [REPORT.pdf](REPORT.pdf) | Final project report covering problem formulation, methodology, experimental results, discussion, and conclusions. |

Keep these Python files together in the project folder.

## Run the complete pipeline

Run commands from the project folder so relative `results/` paths resolve correctly:

```bash
python hyperparameter_tuning.py
python experiments.py
python startup_delay_experiment.py
python training_budget_experiment.py
python deep_hyperparameter_tuning.py
python deep_rl_experiments.py
python statistical_analysis.py
python generate_figures.py
```

The stages work as follows:

1. **Tabular tuning:** tests 27 combinations per algorithm, three training seeds, and 1,000 episodes per run on periodic traffic. Settings are selected using 20 validation traces and saved to `results/tuning/best_params.json`.
2. **Initial comparison:** trains three fresh agents per tabular algorithm and workload, tunes both baselines on validation data, and evaluates four controllers on 30 shared held-out traces per workload.
3. **Startup-delay experiment:** varies startup delay while keeping the training budget fixed. Agents are trained afresh and baselines are retuned for each workload/delay. The selected tabular learning hyperparameters remain fixed.
4. **Training-budget experiment:** at delay 4, continues each tabular agent from 1,000 to 3,000 episodes. Evaluation uses a separate checkpoint copy to preserve the training agent's random state. Baselines do not train; their results are repeated at both budgets.
5. **Deep tuning:** tests six settings per deep algorithm: three learning rates and two discount factors. Each candidate uses two seeds and 300 training episodes on periodic traffic at delay 1. Selection uses validation traces, not held-out test results.
6. **Six-controller comparison:** reuses the saved tabular checkpoints and validation-selected baselines from `comparison/` and `training_budget/`, then trains the deep agents with matching per-case training budgets and workload seed ranges. All six controllers are evaluated on the same 30 fresh held-out traces for each workload and case.
7. **Statistics:** analyzes the full combined six-controller results, reporting corrected pairwise comparisons and descriptive changes between settings.
8. **Figures:** reads the saved CSVs and exports charts without retraining or evaluating any agents.

Run the deep comparison **without `--delay`** to create one combined `results/deep_comparison/` folder containing both cases. Optional `--delay 1` or `--delay 4` runs create separate suffixed folders.

## Open the desktop demo

After the full experiment has saved the model checkpoints, run:

```bash
python simulator.py
```

Optional starting settings:

```bash
python simulator.py --results results --delay 4 --workload bursty --seed 42
```

The interface supports Manual, Fixed Capacity, Threshold, Q-Learning, SARSA, DQN, and Double DQN modes. Learned controllers are available when compatible checkpoints can be loaded.

- **Controller selection:** switches the policy and starts a fresh episode.
- **Workload selection:** switches between steady, periodic, and bursty traffic and starts a fresh episode.
- **Startup-delay selection:** switches between 0, 1, 2, and 4 steps and reloads compatible experiment cases.
- **Run/Pause and Step:** control playback or advance one decision at a time.
- **Add server / Remove server:** apply a scaling action and advance one step in Manual mode.
- **Reset:** restarts the current trace. The speed slider adjusts playback timing.


## Quick integration checks

Check the initial tabular pipeline with:

```bash
python hyperparameter_tuning.py --quick
python experiments.py --quick --params results/tuning_smoke/best_params.json
```

After **full tabular tuning** exists, additional shortened checks are available:

```bash
python startup_delay_experiment.py --quick
python training_budget_experiment.py --quick
python deep_hyperparameter_tuning.py --quick
python deep_rl_experiments.py --quick
```

The deep tuning script requires the original **full** tabular tuning file even in quick mode. The quick deep comparison also requires full tabular tuning and a completed deep tuning file; it can use the deep smoke-tuning output if the full deep tuning file does not exist.

Quick checks use separate `_smoke` output folders and reduced budgets. They verify integration and do not provide quality results. The statistics and figure scripts expect complete full-run data. The current desktop demo does not load smoke checkpoints.

## Generated results

| Folder or file | Contents |
|---|---|
| `results/tuning/` | Selected tabular settings, grid results, and validation records. |
| `results/comparison/` | Initial four-controller summaries, test records, learning curves, metadata, and tabular checkpoints. |
| `results/startup_delay/` | Four-delay experiment results, learning curves, metadata, and checkpoints. |
| `results/training_budget/` | Results at both training checkpoints, continued learning curves, metadata, and tabular checkpoints. |
| `results/deep_tuning/` | Selected DQN/Double DQN settings, candidate summaries, training records, and validation records. |
| `results/deep_comparison/` | Combined six-controller results for both delay/budget cases, deep learning curves, metadata, timing, and deep checkpoints. |
| `results/statistics/statistical_comparisons.csv` | Pairwise differences, standard errors, Holm-adjusted p-values, and Bonferroni-adjusted confidence intervals. |
| `results/statistics/descriptive_statistics.csv` | Mean performance and descriptive variation across workloads and fitted agents. |
| `results/statistics/joint_setting_changes.csv` | Descriptive differences between delay 1 / 1,000 episodes and delay 4 / 3,000 episodes. |
| `results/statistics/analysis_notes.json` | Statistical protocol, correction families, assumptions, and limitations. |
| `results/figures/` | Cost/queue comparisons, learning curves, delay/budget effects, deep tuning heatmaps, and a statistical comparison plot. |

Experiment folders generally contain `summary.csv`, `test_runs.csv`, `experiment_config.json`, learning-curve CSVs, and `models/`. Tabular checkpoints are JSON; deep checkpoints are `.pt` files. Deep learning curves are saved as `deep_learning_curves.csv`.

Start with **`results/deep_comparison/summary.csv`** for the final six-controller comparison. Use `results/comparison/summary.csv` for the original four-controller study. Consult metadata to identify training budgets, workload seeds, environment settings, and baseline parameters.

## Statistical analysis and interpretation

The analysis includes all three workloads and both final experiment cases. Cost is the primary outcome; average queue is secondary.

- **Workload-paired analysis:** averages the three fitted RL agents on each workload, then compares controllers using 30 paired workload differences. It measures workload variation conditional on those fitted agents.
- **Training-seed analysis:** averages each fitted agent over the fixed test set, then compares independent training groups using Welch/one-sample t approximations. Baselines have no training-seed variation. Only three fitted agents per RL method provide limited evidence about retraining uncertainty.

Neither analysis jointly estimates training and workload uncertainty. P-values use Holm correction and confidence intervals use Bonferroni correction, separately for each analysis/metric family. Because the corrections differ, a Holm significance flag need not agree with whether a Bonferroni interval excludes zero. The intervals rely on the t-approximation assumptions.

Differences are **method A minus method B**; negative values favor A because lower cost and queue are better. The statistical figure selects the **workload-paired cost analysis** and shows selected tabular-versus-deep comparisons with adjusted intervals.

The two final cases change both startup delay and training budget. Differences between those cases cannot be attributed solely to startup delay. Use the fixed-budget `startup_delay/` experiment for the controlled tabular delay study.

## Figures

```bash
python generate_figures.py
```

The updated script includes all three workloads, reads `comparison/` and the combined `deep_comparison/`, and uses the updated statistics schema.

Performance-chart error bars show population SD across test workloads after averaging fitted agents. Learning curves use 100-episode block averages with SD across the three seed-level means. These SD bars/bands are descriptive variation, not confidence intervals. The statistical figure instead uses adjusted confidence intervals.