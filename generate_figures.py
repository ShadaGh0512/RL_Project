"""Create figures for the Cloud Server Auto-Scaling project.

Run this file in the RL_Project directory after experiments have finished:
    python generate_figures.py

Reads saved CSV files only. No agent is trained or evaluated again.
PNG (300 dpi) are written to results/figures.
Uses comparison/, deep_comparison/ folder, and all three workloads.
The statistical figure selects workload_paired tests with adjusted intervals.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Use one consistent controller order across every chart
METHODS = ["Fixed Capacity", "Threshold-Based", "Q-Learning", "SARSA", "DQN", "Double DQN"]
# The initial comparison includes two baselines and the two tabular RL methods
TABULAR = METHODS[:4]
# The four methods that learn policies rather than using fixed rules
LEARNED = METHODS[2:]
# Assign a consistent color to each controller throughout the figures
COLORS = {
    "Fixed Capacity": "#64748B",
    "Threshold-Based": "#A37C39",
    "Q-Learning": "#0072B2",
    "SARSA": "#009E73",
    "DQN": "#D55E00",
    "Double DQN": "#8763A6",
}
# Use shorter axis labels where space is limited
SHORT = {
    "Fixed Capacity": "Fixed",
    "Threshold-Based": "Threshold",
    "Q-Learning": "Q-Learning",
    "SARSA": "SARSA",
    "DQN": "DQN",
    "Double DQN": "Double DQN",
}

# Plot all three workload types in a consistent order
SCENARIOS = ("steady", "periodic", "bursty")

# Map CSV metric names to readable axis labels and their units
METRICS = {
    "total_cost": "Total cost (cost units)",
    "average_queue": "Average queue (requests)",
}
# Apply shared typography, colors, and export settings to all figures
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#A2AAB4",
    "axes.labelcolor": "#263544",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#17283A",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with path.open(encoding="utf-8-sig", newline="") as f:
        # Represent each record as a dictionary of column names and values
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No data in {path}")
    return rows


def need(condition, text):
    # Raise a readable validation error for an invalid plotting input
    if not condition:
        raise ValueError(text)


def verify_groups(rows, names, scenarios, trials=30):
    # Require full evaluations on 30 traces rather than smoke-test outputs
    need(all(int(r["test_workloads"]) == trials for r in rows),
         "Expected full results (30 held-out workloads), not --quick output.")
    # Check every requested workload panel
    for scenario in scenarios:
        # Require a summary record for every controller displayed in that panel
        for algorithm in names:
            need(any(r["scenario"] == scenario and r["algorithm"] == algorithm for r in rows),
                 f"Missing {scenario}/{algorithm}")


def exact(rows, **selectors):
    # Select records matching every requested column/value pair
    result = [
        r for r in rows
        if all(str(r.get(key)) == str(value) for key, value in selectors.items())
    ]
    
    need(len(result) == 1, f"Expected one matching summary row for {selectors}, found {len(result)}")
    return result[0]


def case_rows(rows, delay, budget):
    """Select one delay/budget case from a combined deep-comparison CSV."""
    # Separate combined-file records by both startup delay and training budget
    selected = [row for row in rows
                if int(row["startup_delay"]) == delay
                and int(row["training_budget"]) == budget]
    
    need(bool(selected), f"No combined results for delay={delay}, budget={budget}")
    return selected


def mean_sd(row, metric):
    # Read the mean and population standard deviation stored by the experiment script
    return float(row["mean_" + metric]), float(row["std_" + metric])


def decorate(ax, ylabel=None):
    # Place grid lines behind bars, lines, and uncertainty bands
    ax.set_axisbelow(True)
    # Add a light horizontal grid to help compare plotted values
    ax.yaxis.grid(True, color="#E4E8ED", linewidth=0.8)
    # Keep tick marks consistent across plots
    ax.tick_params(axis="both", length=3, color="#94A3B8")
    # Only label the vertical axis when a label was requested
    if ylabel:
        ax.set_ylabel(ylabel)


def header(fig, title, subtitle=None, bottom=0.13):
    fig.suptitle(title, x=0.06, y=0.985, ha="left", va="top", fontsize=19, fontweight="bold")
    # Display experiment settings beneath the main title
    if subtitle:
        fig.text(0.06, 0.89, subtitle, fontsize=10.5, color="#526577", ha="left", va="top")
    # Reserve space for labels, legends, and explanatory notes
    fig.subplots_adjust(left=0.09, right=0.975, top=0.79, bottom=bottom, wspace=0.28, hspace=0.48)


def note(fig, text):
    # Add a footer explaining how to interpret the chart
    fig.text(0.06, 0.025, text, ha="left", va="bottom", fontsize=9, color="#526577")


def save(fig, path):
    # Export a 300-dpi raster image
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.12)

    # Release the figure
    plt.close(fig)


def metrics_bars(rows, scenarios, methods, metric, path, title, subtitle):
    verify_groups(rows, methods, scenarios)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.3 * len(scenarios), 4.8), squeeze=False)
    # Draw a separate panel for each workload type
    for idx, scenario in enumerate(scenarios):
        ax = axes[0, idx]
        # Collect the controller means and variability for this metric
        entries = [mean_sd(exact(rows, scenario=scenario, algorithm=a), metric) for a in methods]
        # Split the collected values into parallel mean and SD arrays
        means, stds = np.array(entries).T
        # Create evenly spaced horizontal positions for controller labels
        x = np.arange(len(methods))
        # Draw means as bars and standard deviations as error bars
        ax.bar(x, means, yerr=stds, color=[COLORS[a] for a in methods], width=0.68,
               capsize=3, error_kw={"linewidth": 1.1, "ecolor": "#445263"})
        
        ax.set_xticks(x, [SHORT[a] for a in methods], rotation=27, ha="right")
        # Identify the workload or algorithm shown in the panel
        ax.set_title(scenario.title())
        
        ax.set_ylim(bottom=0)
        # Apply shared grid styling and show units on the left panel
        decorate(ax, METRICS[metric] if idx == 0 else None)
    header(fig, title, subtitle, bottom=0.24)
    note(fig, "Mean ± population SD across 30 test workloads, after averaging trained agents. Lower is better.")
    # Write the output and close this figure
    save(fig, path)


def delay_plot(rows, metric, path):
    verify_groups(rows, TABULAR, SCENARIOS)
    # Use the four startup delays from the sensitivity experiment
    delays = [0, 1, 2, 4]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))
    # Draw a separate panel for each workload type
    for idx, scenario in enumerate(SCENARIOS):
        ax = axes[idx]
        # Draw one line for each baseline or tabular learning method
        for alg in TABULAR:
            means, stds = np.array([
                mean_sd(exact(rows, startup_delay=d, scenario=scenario, algorithm=alg), metric)
                for d in delays
            ]).T
            # Connect measurements to show how performance changes
            ax.plot(delays, means, color=COLORS[alg], marker="o", linewidth=2, markersize=5, label=alg)
            # Shade one standard deviation around the plotted mean
            ax.fill_between(delays, np.maximum(0, means - stds), means + stds,
                            color=COLORS[alg], alpha=0.11, linewidth=0)
        
        ax.set_xticks(delays)
        ax.set_xlabel("Startup delay (steps)")
        # Identify the workload or algorithm shown in the panel
        ax.set_title(scenario.title())
        ax.set_ylim(bottom=0)
        # Apply shared grid styling and show units on the left panel
        decorate(ax, METRICS[metric] if idx == 0 else None)
    header(fig, ("Startup delay vs. " + ("total cost" if metric == "total_cost" else "queue length")),
           "Fresh training at each delay • 1,000 episodes per learned agent", bottom=0.25)
    # Share one legend across all panels in the figure
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 0.085))
    note(fig, "Bands show ±1 population SD across test workloads. Panels use independent vertical scales.")
    # Write the output and close this figure
    save(fig, path)


def budget_bars(rows, metric, path):
    verify_groups(rows, TABULAR, SCENARIOS)
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(14.5, 5.4))
    # Draw a separate panel for each workload type
    for idx, scenario in enumerate(SCENARIOS):
        ax = axes[idx]
        # Create evenly spaced horizontal positions for controller labels
        x = np.arange(len(TABULAR))
        # Place the 1000- and 3000-episode bars next to each other
        for j, budget in enumerate((1000, 3000)):
            means, stds = np.array([
                mean_sd(exact(rows, training_budget=budget, scenario=scenario, algorithm=a), metric)
                for a in TABULAR
            ]).T
            # Draw means as bars and standard deviations as error bars
            ax.bar(x + (j - 0.5) * 0.35, means, width=0.33, yerr=stds,
                   color=("#A5B5C6", "#236E9A")[j], label=f"{budget:,} episodes",
                   capsize=3, error_kw={"linewidth": 1.0, "ecolor": "#526577"})
    
        ax.set_xticks(x, [SHORT[a] for a in TABULAR], rotation=23, ha="right")
        # Identify the workload or algorithm shown in the panel
        ax.set_title(scenario.title())
        ax.set_ylim(bottom=0)
        # Apply shared grid styling and show units on the left panel
        decorate(ax, METRICS[metric] if idx == 0 else None)
    header(fig, "Effect of longer training: " + ("cost" if metric == "total_cost" else "queue"),
           "Startup delay = 4 • same model continued from 1,000 to 3,000 episodes", bottom=0.26)
    # Share one legend across all panels in the figure
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 0.075))
    note(fig, "Baseline measurements are identical at both budgets. Error bars: ±1 population SD.")
    # Write the output and close this figure
    save(fig, path)


def blocked_curves(rows, scenario, algorithms, block=100, delay=None, budget=None, expected_episodes=1000):
    # Compute means within each training seed and block before combining seeds
    by_run = defaultdict(list)
    for r in rows:
        if r["scenario"] != scenario or r["algorithm"] not in algorithms:
            continue
        if delay is not None and int(r.get("startup_delay", delay)) != delay:
            continue
        if budget is not None and int(r.get("training_budget", budget)) != budget:
            continue
        
        # Convert the saved episode index from text to an integer
        ep = int(r["episode"])
        # Assign each episode to the end of its non-overlapping 100-episode block
        end = ((ep - 1) // block + 1) * block
        # Store both episode number and reward so duplicates/gaps can be detected
        by_run[r["algorithm"], r["agent_seed"], end].append((ep, float(r["reward"])))
    
    # Collect one complete smoothed learning curve per algorithm
    answer = {}
    # Build and validate each requested algorithm curve separately
    for a in algorithms:
        # Find the observed block endpoints for this algorithm
        ends = sorted({end for alg, seed, end in by_run if alg == a})
        need(bool(ends), f"No learning curve data for {scenario}/{a}")
        need(ends == list(range(block, expected_episodes + 1, block)),
             f"Expected {expected_episodes} complete episodes: {scenario}/{a}")
        # Accumulate the cross-seed mean and SD of each block
        means, stds = [], []
        for e in ends:
            # Collect the individual training-seed trajectories for this block
            runs = {seed: v for (alg, seed, end), v in by_run.items() if alg == a and end == e}
            need(set(runs) == {"42", "43", "44"}, f"Expected seeds 42,43,44 for {a}, block {e}")
            values = []
            # Validate and average each fitted agent separately before combining agents
            for seed, v in runs.items():
                need(sorted(ep for ep, _ in v) == list(range(e - block + 1, e + 1)),
                     f"Missing or repeated episodes for {scenario}/{a}/seed {seed}, block {e}")
                # Calculate the mean reward within this agent’s episode block
                values.append(np.mean([reward for _, reward in v]))
            # Average the three seed-level block means
            means.append(float(np.mean(values)))
            # Measure population SD across the three seed-level block means
            stds.append(float(np.std(values)))
        # Return matching arrays of episode endpoints, means, and SDs
        answer[a] = (np.array(ends), np.array(means), np.array(stds))
    return answer


def draw_curves(ax, curves):
    # Draw each learning algorithm with its consistent controller color
    for a, (x, mean, std) in curves.items():
        ax.plot(x, mean, color=COLORS[a], linewidth=2, label=a)
        # Shade one standard deviation around the plotted mean
        ax.fill_between(x, mean - std, mean + std, color=COLORS[a], alpha=0.10, linewidth=0)
    # Describe the horizontal quantity shown in this chart
    ax.set_xlabel("Training episodes")
    decorate(ax, "Mean episode reward")


def tabular_learning(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))
    for scenario, ax in zip(SCENARIOS, axes):
        # Aggregate and validate training rewards into non-overlapping episode blocks
        curves = blocked_curves(rows, scenario, ("Q-Learning", "SARSA"))
        # Plot the resulting means and seed-variation bands
        draw_curves(ax, curves)
        # Identify the workload or algorithm shown in the panel
        ax.set_title(scenario.title())
    header(fig, "Tabular RL learning curves", "Startup delay = 1 • 100-episode block averages", bottom=0.24)
    # Share one legend across all panels in the figure
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 0.08))
    note(fig, "Lines: mean of three training seeds. Shading: ±1 SD of their block means. Higher reward is better.")
    # Write the output and close this figure
    save(fig, path)


def budget_learning(rows, path):
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(14.5, 5.0))
    for scenario, ax in zip(SCENARIOS, axes):
        # Aggregate and validate training rewards into non-overlapping episode blocks
        curves = blocked_curves(rows, scenario, ("Q-Learning", "SARSA"), expected_episodes=3000)
        # Plot the resulting means and seed-variation bands
        draw_curves(ax, curves)
        ax.axvline(1000, linestyle="--", color="#64748B", linewidth=1)
        ax.set_title(scenario.title())
    header(fig, "Learning beyond 1,000 episodes", "Startup delay = 4 • continued training", bottom=0.24)
    # Share one legend across all panels in the figure
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 0.08))
    note(fig, "100-episode block means across three seeds; dashed line marks the initial checkpoint.")
    # Write the output and close this figure
    save(fig, path)


def deep_bars(r1, r4, metric, path):
    for rows in (r1, r4):
        verify_groups(rows, METHODS, SCENARIOS)
    fig, axes = plt.subplots(2, len(SCENARIOS), figsize=(17.5, 9.3), sharey=True)
    # Use a shared vertical scale across deep-comparison panels for this metric
    upper = max(sum(mean_sd(r, metric)) for rows in (r1, r4) for r in rows) * 1.12
    # Use one subplot row for each delay/budget combination
    for row_idx, (delay, rows, budget) in enumerate(((1, r1, 1000), (4, r4, 3000))):
        for col_idx, scenario in enumerate(SCENARIOS):
            ax = axes[row_idx, col_idx]
            means, stds = np.array([
                mean_sd(exact(rows, scenario=scenario, algorithm=a), metric)
                for a in METHODS
            ]).T
            # Create evenly spaced horizontal positions for controller labels
            x = np.arange(len(METHODS))
            # Draw means as bars and standard deviations as error bars
            ax.bar(x, means, yerr=stds, width=0.68, color=[COLORS[a] for a in METHODS],
                   capsize=3, error_kw={"linewidth": 1.1, "ecolor": "#445263"})

            ax.set_xticks(x, [SHORT[a] for a in METHODS], rotation=23, ha="right")
            ax.set_title(f"{scenario.title()}  |  Delay {delay}  |  {budget:,} ep.")
            # Apply shared grid styling and show units on the left panel
            decorate(ax, METRICS[metric] if col_idx == 0 else None)
            # Keep the plotted cost or queue scale anchored at zero
            ax.set_ylim(0, upper)
    header(fig, "Six-controller comparison: " + ("total cost" if metric == "total_cost" else "queue length"),
           "All methods evaluated on the same 30 held-out workloads within each case.", bottom=0.13)
    note(fig, "Mean ± population SD. Training budgets differ between delays; use these panels for within-case comparisons.")
    # Write the output and close this figure
    save(fig, path)


def deep_learning(tabular1, tabular4, deep1, deep4, path):
    fig, axes = plt.subplots(2, len(SCENARIOS), figsize=(17.5, 8.5))
    # Pair the correct tabular and deep training histories for each setting
    for i, (delay, budget, tab, deep) in enumerate(((1, 1000, tabular1, deep1), (4, 3000, tabular4, deep4))):
        for j, scenario in enumerate(SCENARIOS):
            ax = axes[i, j]
            # Aggregate and validate training rewards into non-overlapping episode blocks
            curves = blocked_curves(tab, scenario, ("Q-Learning", "SARSA"), delay=delay, expected_episodes=budget)
            # Add DQN and Double DQN curves to the two tabular curves
            curves.update(blocked_curves(deep, scenario, ("DQN", "Double DQN"), delay=delay, budget=budget, expected_episodes=budget))
            # Plot the resulting means and seed-variation bands
            draw_curves(ax, curves)
            ax.set_title(f"{scenario.title()}  |  Delay {delay}")
    header(fig, "Tabular vs. deep RL learning curves",
           "100-episode block means • same training budget and workload ranges within each case", bottom=0.17)
    # Share one legend across all panels in the figure
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 0.065))
    note(fig, "Shading: ±1 SD across the three seed-level block means. Vertical scales are independent.")
    # Write the output and close this figure
    save(fig, path)


def tuning_plot(rows, path):
    methods = ("DQN", "Double DQN")
    # Read the tested learning rates from the tuning results
    lr_values = sorted({float(r["learning_rate"]) for r in rows})
    # Read the tested discount factors from the tuning results
    gamma_values = sorted({float(r["gamma"]) for r in rows})
    # Require the full search grid, rather than quick tuning output
    need(len(lr_values) == 3 and len(gamma_values) == 2 and len(rows) == 12,
         "Expected the complete 12-candidate deep tuning grid")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.9))
    # Use the same color scale for both algorithm heatmaps
    vmin = min(float(r["mean_validation_cost"]) for r in rows)
    # Find the largest validation cost to define the upper color-scale limit
    vmax = max(float(r["mean_validation_cost"]) for r in rows)
    for ax, a in zip(axes, methods):
        # Allocate one heatmap cell for each learning-rate/discount-factor combination
        matrix = np.empty((len(lr_values), len(gamma_values)))
        for i, lr in enumerate(lr_values):
            for j, g in enumerate(gamma_values):
                # Find the validation result for this exact algorithm and parameter pair
                matching = [r for r in rows if r["algorithm"] == a
                            and float(r["learning_rate"]) == lr and float(r["gamma"]) == g]
                need(len(matching) == 1, f"Missing tuning candidate: {a}/{lr}/{g}")
                matrix[i, j] = float(matching[0]["mean_validation_cost"])
        
        # Display validation costs as a heatmap with a common color scale
        image = ax.imshow(matrix, cmap="YlGnBu_r", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(lr_values)):
            for j in range(len(gamma_values)):
                ax.text(j, i, f"{matrix[i,j]:.1f}", ha="center", va="center",
                        color="white" if matrix[i,j] < vmin + 0.42 * (vmax - vmin) else "#17283A",
                        fontsize=12)
        
        # Find the lowest-cost candidate for this algorithm
        best = np.unravel_index(np.argmin(matrix), matrix.shape)
        # Outline the selected candidate so the chosen parameters are visible
        ax.add_patch(plt.Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1, fill=False,
                                   edgecolor="#D55E00", linewidth=2.5))
        
        ax.set_xticks(range(len(gamma_values)), [str(g) for g in gamma_values])
        ax.set_yticks(range(len(lr_values)), [f"{lr:g}" for lr in lr_values])
        # Describe the horizontal quantity shown in this chart
        ax.set_xlabel("Discount factor")
        ax.set_ylabel("Learning rate")
        ax.set_title(a)
    header(fig, "Deep RL hyperparameter search", "Mean validation cost • lower is better • outlined cells selected", bottom=0.18)
    # Reserve space for labels, legends, and explanatory notes
    fig.subplots_adjust(right=0.87)
    # Reserve a separate axis for the shared heatmap color bar
    cax = fig.add_axes([0.9, 0.21, 0.018, 0.54])
    fig.colorbar(image, cax=cax, label="Validation cost")
    note(fig, "Periodic validation workloads, delay = 1, 300 episodes and two training seeds per candidate.")
    # Write the output and close this figure
    save(fig, path)


def statistical_forest(rows, path):
    # Show two selected tabular-versus-deep comparisons in the forest plot
    pairs = [("Q-Learning", "DQN"), ("SARSA", "Double DQN")]
    fig, ax = plt.subplots(figsize=(12.5, 8.0))
    # Collect labels and statistical result rows before plotting intervals
    entries = []
    for delay in (1, 4):
        for scenario in SCENARIOS:
            for a, b in pairs:
                r = exact(rows, analysis="workload_paired", metric="total_cost",
                          startup_delay=delay, training_budget=1000 if delay == 1 else 3000,
                          scenario=scenario, method_a=a, method_b=b)
                entries.append((f"D={delay}  {scenario.title()}  |  {SHORT[a]} − {SHORT[b]}", r))
    # Place comparison labels from top to bottom in their collected order
    y = np.arange(len(entries))[::-1]
    for yi, (label, r) in zip(y, entries):
        # Read the mean tabular-minus-deep cost difference
        center = float(r["difference_a_minus_b"])
        # Use the Bonferroni simultaneous interval columns from statistical_analysis.py
        low, high = float(r["ci95_familywise_low"]), float(r["ci95_familywise_high"])
        # Color points using Holm-adjusted significance, which may differ from interval exclusion of zero
        significant = str(r["significant_at_0_05"]).lower() == "true"
        # Plot the effect estimate and adjusted confidence interval horizontally
        ax.errorbar(center, yi, xerr=[[center - low], [high - center]], fmt="o",
                    color="#0072B2" if significant else "#64748B",
                    markersize=6, capsize=4, linewidth=1.7)
    # Zero represents equal mean cost; negative differences favor the tabular method
    ax.axvline(0, color="#526577", linestyle="--", linewidth=1.2)
    ax.set_yticks(y, [e[0] for e in entries])
    ax.set_xlabel("Paired mean cost difference (tabular minus deep)")
    ax.xaxis.grid(True, color="#E4E8ED")
    # Place grid lines behind bars, lines, and uncertainty bands
    ax.set_axisbelow(True)
    header(fig, "Paired comparison of tabular and deep RL",
           "Negative favors tabular • Bonferroni simultaneous 95% confidence intervals", bottom=0.18)
    # Reserve space for labels, legends, and explanatory notes
    fig.subplots_adjust(left=0.38, right=0.96)
    # Explain marker colors separately from the interval correction
    ax.legend(handles=[Line2D([0],[0], marker="o", color="#0072B2", linestyle="",
                              label="Holm-adjusted p < 0.05"),
                       Line2D([0],[0], marker="o", color="#64748B", linestyle="",
                              label="Not significant")], loc="lower right")
    note(fig, "Workload-paired analysis, conditional on fitted agents. Holm p-values and Bonferroni intervals may disagree.")
    # Write the output and close this figure
    save(fig, path)


def main(results, out):
    r = Path(results)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Track figures successfully saved
    completed = []
    # Track figures that could not be made because of invalid or missing data
    skipped = []

    # Load the required CSVs and isolate input errors to the current figure
    def render(name, function, *inputs):
        try:
            # Read each input relative to the common results folder
            datasets = [read_csv(r / p) for p in inputs]
            # Pass loaded tables to the selected plotting function
            function(*datasets, out / name)
            # Record successful rendering for the final progress summary
            completed.append(name)
            print(f"Created {name}.png and .pdf")
     
        except (FileNotFoundError, KeyError, ValueError) as exc:
            plt.close("all")
            skipped.append((name, str(exc)))
            warnings.warn(f"Skipped {name}: {exc}")

    # Initial tabular cost comparison across all three workloads
    render("01_tabular_cost",
           lambda rows, path: metrics_bars(rows, SCENARIOS, TABULAR, "total_cost", path,
               "Cloud autoscaling: total cost", "Initial four-controller comparison • startup delay = 1"),
           "comparison/summary.csv")
    
    # Initial tabular queue comparison across all three workloads
    render("02_tabular_queue",
           lambda rows, path: metrics_bars(rows, SCENARIOS, TABULAR, "average_queue", path,
               "Cloud autoscaling: queue length", "Initial four-controller comparison • startup delay = 1"),
           "comparison/summary.csv")
    
    # Q-learning and SARSA learning curves from the original comparison
    render("03_tabular_learning", tabular_learning, "comparison/learning_curves.csv")
    
    # Cost sensitivity to startup delay at the fixed training budget
    render("04_startup_delay_cost", lambda rows, path: delay_plot(rows, "total_cost", path),
           "startup_delay/summary.csv")
    
    # Queue sensitivity to startup delay at the fixed training budget
    render("05_startup_delay_queue", lambda rows, path: delay_plot(rows, "average_queue", path),
           "startup_delay/summary.csv")
    
    # Compare cost at the smaller and larger training checkpoints
    render("06_training_budget_cost", lambda rows, path: budget_bars(rows, "total_cost", path),
           "training_budget/summary.csv")
    
    # Compare average queue at the two training checkpoints
    render("07_training_budget_queue", lambda rows, path: budget_bars(rows, "average_queue", path),
           "training_budget/summary.csv")
    
    # Show continued learning up to 3000 episodes for all workloads
    render("08_training_budget_learning", budget_learning, "training_budget/learning_curves.csv")
    
    # Visualize the saved deep-RL validation search
    render("09_deep_tuning", tuning_plot, "deep_tuning/grid_results.csv")
    
    # Read the combined summary and select each delay/budget case explicitly
    render("10_deep_comparison_cost", lambda a, b, path: deep_bars(case_rows(a, 1, 1000), case_rows(b, 4, 3000), "total_cost", path),
           "deep_comparison/summary.csv", "deep_comparison/summary.csv")
    
    # Use the same combined summaries to compare queue lengths
    render("11_deep_comparison_queue", lambda a, b, path: deep_bars(case_rows(a, 1, 1000), case_rows(b, 4, 3000), "average_queue", path),
           "deep_comparison/summary.csv", "deep_comparison/summary.csv")
    
    # Combine tabular histories with the matching cases in the single deep history CSV
    render("12_deep_learning_curves",
           lambda tab1, tab4, d1, d4, path: deep_learning(
               tab1, tab4, case_rows(d1, 1, 1000), case_rows(d4, 4, 3000), path),
           "comparison/learning_curves.csv", "training_budget/learning_curves.csv",
           "deep_comparison/deep_learning_curves.csv", "deep_comparison/deep_learning_curves.csv")
    
    # Plot selected workload-paired tests using the updated statistics schema
    render("13_statistical_effects", statistical_forest, "statistics/statistical_comparisons.csv")

    print(f"\nCreated {len(completed)} of 13 requested figures (PNG and PDF) in {out}")
    if skipped:
        print("Missing or invalid inputs (not plotted):")
        for name, reason in skipped:
            print(f"  {name}: {reason}")
    else:
        print("All requested figures generated.")


# Run the export pipeline only when this script is executed directly
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate final autoscaling figures")
    p.add_argument("--results", default="results", help="Results directory")
    p.add_argument("--out", default="results/figures", help="Output directory")
    args = p.parse_args()
    # Generate all available figures from the saved experiment tables
    main(args.results, args.out)
