"""Analyze six autoscaling controllers on steady, periodic and bursty traffic.

Run: python statistical_analysis.py
Default input: results/deep_comparison/test_runs.csv (both experiment cases).
Split files remain supported with --delay1 FILE --delay4 FILE.
Requires numpy and scipy. No models are trained or modified.

Two distinct analyses are reported:
* workload_paired: paired t-tests across test workloads after averaging fitted
  agents; inference is conditional on these fitted agents.
* training_seed: t-tests across independent fitted agents after averaging each
  over the fixed test set; inference is conditional on those test workloads.
  Only three agents per RL method gives weak evidence about retraining.
Neither analysis jointly captures both sources of uncertainty.

Holm-adjusted p-values and Bonferroni simultaneous 95% confidence intervals
are computed separately for each analysis/metric family. Intervals and tests
use different corrections, so their significance decisions may differ.
Delay 1 / 1000 episodes versus delay 4 / 3000 episodes is a joint change,
not an isolated experiment on startup delay.
"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

# The first two controllers are untrained baselines; the other four have fitted agents
ALGORITHMS = ("Fixed Capacity", "Threshold-Based", "Q-Learning", "SARSA", "DQN", "Double DQN")
SCENARIOS = ("steady", "periodic", "bursty")

# Analyze operating cost and average backlog as separate outcome families
METRICS = ("total_cost", "average_queue")
# Each tuple identifies (startup delay, number of training episodes)
CASES = ((1, 1000), (4, 3000))

# These strings must match the agent_seed column in the experiment CSV
SEEDS = ("42", "43", "44")


def read_rows(path):
    """Read a CSV; tolerate a UTF-8 BOM, as produced by some editors."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        # Convert each CSV row to a dictionary keyed by its column names
        return list(csv.DictReader(f))


def validate(rows, delay, budget):
    """Check every controller has the same 30 held-out traces and seed set."""
    # Index records by scenario, controller, fitted-agent seed, and workload seed
    values = {}
    # Inspect each record before using it in any statistical calculation
    for row in rows:
        key = (row["scenario"], row["algorithm"], row["agent_seed"], int(row["workload_seed"]))
        if key in values:
            raise ValueError(f"Duplicate record in case {(delay, budget)}: {key}")
        # Analyze total cost and average queue independently, each with its own corrections
        for metric in METRICS:
            if not np.isfinite(float(row[metric])):
                raise ValueError(f"Nonfinite {metric}: {key}")
        # Store the validated record for direct lookup later
        values[key] = row
    
    # Collect distinct workload seeds and keep their order consistent across controllers
    workloads = sorted({key[3] for key in values})
    # This script expects the full experiment, rather than a quick integration run
    if len(workloads) != 30:
        raise ValueError(f"Case {(delay, budget)} requires 30 workloads; found {len(workloads)}.")
    # Construct all required combinations: 3 scenarios x 14 agent/baseline rows x 30 traces = 1260
    expected = {
        (scenario, algorithm, seed, workload)
        for scenario in SCENARIOS for algorithm in ALGORITHMS
        for seed in (("baseline",) if algorithm in ALGORITHMS[:2] else SEEDS)
        for workload in workloads
    }
    # Reject missing evaluations, unknown controllers, and unexpected agent seeds
    if set(values) != expected:
        raise ValueError(
            f"Case {(delay, budget)} needs {len(expected)} complete records. "
            f"Missing: {len(expected - set(values))}; unexpected: {len(set(values) - expected)}. "
            "Run the full comparison with all three workloads first."
        )
    # Return both the lookup table and the ordered list used for paired comparisons
    return values, workloads


def load_cases(results, delay1=None, delay4=None):
    """Read one combined CSV or two explicitly supplied case files."""
    # Separate input files must be supplied together; mixing input modes is rejected
    if bool(delay1) != bool(delay4):
        raise ValueError("Supply both --delay1 and --delay4, or neither.")
    
    # Use either the two explicit files or the single combined results file
    paths = [Path(delay1), Path(delay4)] if delay1 else [Path(results)]
    # Keep the two experiment settings separate throughout the analysis
    buckets = {case: [] for case in CASES}
    # In split mode, the first file must contain case 1 and the second case 4
    for index, path in enumerate(paths):
        # Read each evaluation from the current input file
        for row in read_rows(path):
            # Read the setting from CSV columns rather than inferring it from the folder name
            case = (int(row["startup_delay"]), int(row["training_budget"]))

            if case not in buckets or (delay1 and case != CASES[index]):
                raise ValueError(f"Unexpected delay/budget {case} in {path}.")
            
            # Assign this record to its matching delay/budget setting
            buckets[case].append(row)
    
    # Require complete data for both cases before creating analysis outputs
    data = {case: validate(rows, *case) for case, rows in buckets.items()}
    # Matching seed IDs support comparisons across the two experiment settings
    if data[CASES[0]][1] != data[CASES[1]][1]:
        raise ValueError("Both experiment cases must use the same workload seed IDs.")
    
    # Return the validated cases without pooling their measurements
    return data


def matrix(values, workloads, scenario, algorithm, metric):
    """Rows are fitted agents, columns are paired workload traces."""
    # A baseline has one row per trace; an RL method has one row per fitted agent per trace
    seeds = ("baseline",) if algorithm in ALGORITHMS[:2] else SEEDS
    # Build a 1-by-30 baseline matrix or a 3-by-30 RL matrix
    return np.array([[float(values[scenario, algorithm, seed, w][metric])
                      for w in workloads] for seed in seeds])


def t_summary(mean, se, df):
    """Return a two-sided t-test; handle identical observations explicitly."""
    if se == 0:
        return (1.0 if mean == 0 else 0.0), "zero_variance"
    
    # Use both tails of the t distribution because differences in either direction matter
    return float(2 * stats.t.sf(abs(mean / se), df)), "t_approximation"


def training_contrast(x, y):
    """Welch test for independent agents; one-sample test against a baseline.

    Matching numeric seeds do not establish a paired design across algorithms.
    Baselines are deterministic on these traces and have no training variance.
    """
    # Negative differences favor method A because smaller cost and backlog are better
    mean = float(x.mean() - y.mean())
    
    # Estimate variance of each agent mean; a fixed baseline contributes no training variance
    terms = [float(z.var(ddof=1) / len(z)) if len(z) > 1 else 0.0 for z in (x, y)]
    # Independent training groups contribute additively to the variance of their difference
    variance = sum(terms)
    # Calculate the denominator of the Welch-Satterthwaite degrees-of-freedom formula
    denominator = sum(v * v / (len(z) - 1) for v, z in zip(terms, (x, y)) if len(z) > 1)
    # Use Welch degrees of freedom; the fallback is used only in a zero-variance case
    df = variance * variance / denominator if denominator > 0 else 2.0
    
    # Convert estimated variance to standard error and return the test ingredients
    return mean, float(np.sqrt(variance)), df


def adjust_family(rows):
    """Holm p-values and Bonferroni simultaneous intervals within one family."""
    # Count all comparisons in this analysis/metric family before adjusting them
    count = len(rows)
    # Track the largest adjusted p-value encountered so Holm values stay monotone
    running = 0.0
    # Process raw p-values from smallest to largest while preserving the output row order
    for rank, index in enumerate(sorted(range(count), key=lambda i: rows[i]["p_unadjusted"])):
        # Update the original comparison record selected by the sorted index
        row = rows[index]
        running = max(running, min(1.0, (count - rank) * row["p_unadjusted"]))
        # Store the corrected p-value used for the significance decision
        row["p_holm"] = running
        # Flag comparisons whose Holm-adjusted p-value is below 0.05
        row["significant_at_0_05"] = running < 0.05

    for row in rows:
        # Bonferroni splits alpha across every test and both tails, giving wider intervals
        margin = float(stats.t.ppf(1 - 0.05 / (2 * count), row["degrees_of_freedom"]) * row["standard_error"])
        row["ci95_familywise_low"] = row["difference_a_minus_b"] - margin
        row["ci95_familywise_high"] = row["difference_a_minus_b"] + margin
        row["family_tests"] = count
        # Identify the interval correction; Holm is used separately for p-values
        row["interval_adjustment"] = "Bonferroni"


def write_csv(path, rows):
    # Open the output CSV with newline handling that avoids blank rows on Windows
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        # Write descriptive column names before the numeric results
        writer.writeheader()
        # Export all result records to the current CSV
        writer.writerows(rows)


def main(args):
    data = load_cases(args.results, args.delay1, args.delay4)
    out = Path(args.out)
    
    # Create the statistics folder and any missing parent folders
    out.mkdir(parents=True, exist_ok=True)
    
    # Accumulate hypothesis tests, summary statistics, and descriptive setting changes
    comparisons, descriptive, joint_changes = [], [], []
    
    # Analyze total cost and average queue independently, each with its own corrections
    for metric in METRICS:
        families = {"workload_paired": [], "training_seed": []}
        
        # Compare controllers within each setting
        for (delay, budget), (values, workloads) in data.items():
            for scenario in SCENARIOS:
                # Prepare agent-by-workload data for every controller under this condition
                matrices = {a: matrix(values, workloads, scenario, a, metric) for a in ALGORITHMS}
                
                # Calculate descriptive statistics for one controller at a time
                for algorithm, mat in matrices.items():
                    # Store the overall mean plus variation across workloads and across fitted agents
                    descriptive.append({
                        "metric": metric, "startup_delay": delay, "training_budget": budget,
                        "scenario": scenario, "algorithm": algorithm,
                        "n_workloads": len(workloads), "n_fitted_agents": len(mat),
                        "mean": float(mat.mean()),
                        # axis=0 averages fitted agents, leaving one value for each workload
                        "sd_across_workload_means": float(mat.mean(axis=0).std(ddof=1)),
                        # axis=1 averages workloads, leaving one value for each trained agent
                        "sd_across_agent_means": float(mat.mean(axis=1).std(ddof=1)) if len(mat) > 1 else 0.0,
                    })
                # Six controllers produce 15 distinct pairwise comparisons per condition
                for a, b in combinations(ALGORITHMS, 2):
                    # Retrieve the two controller matrices being compared
                    x, y = matrices[a], matrices[b]
                    # Average agents first, then subtract results for the SAME workload column
                    diff = x.mean(axis=0) - y.mean(axis=0)
                    # The paired t-test uses 30 workload differences and 29 degrees of freedom
                    estimates = {
                        "workload_paired": (float(diff.mean()), float(stats.sem(diff)), len(diff) - 1),
                    }
  
                    # Include training uncertainty whenever at least one method has fitted agents
                    if len(x) > 1 or len(y) > 1:
                        # Average each agent over the fixed test set before comparing training groups
                        estimates["training_seed"] = training_contrast(x.mean(axis=1), y.mean(axis=1))
                    
                    # Save a separate comparison record for each applicable uncertainty analysis
                    for analysis, (mean, se, df) in estimates.items():
                        # Calculate the unadjusted p-value and mark degenerate zero-variance cases
                        p, status = t_summary(mean, se, df)
                        # Preserve sample counts and test ingredients so the result is auditable
                        families[analysis].append({
                            "analysis": analysis, "metric": metric, "startup_delay": delay,
                            "training_budget": budget, "scenario": scenario,
                            "method_a": a, "method_b": b,
                            "n_workloads": len(workloads), "n_agents_a": len(x), "n_agents_b": len(y),
                            "mean_a": float(x.mean()), "mean_b": float(y.mean()),
                            "difference_a_minus_b": mean, "standard_error": se,
                            "degrees_of_freedom": df, "p_unadjusted": p, "test_status": status,
                        })
        # Correct across all scenarios and both settings within this outcome/analysis family
        for analysis, rows in families.items():
            # There are 90 workload tests, or 84 training tests after omitting baseline-only pairs
            adjust_family(rows)
            # Add corrected records to the final combined comparison table
            comparisons.extend(rows)
            print(f"{metric}, {analysis}: {sum(r['significant_at_0_05'] for r in rows)}/{len(rows)} Holm-significant.")
        
        # Analyze each traffic pattern separately
        for scenario in SCENARIOS:
            for algorithm in ALGORITHMS:
                # Collect the controller mean for each of the two joint experiment settings
                means = []
                # Keep case order fixed: delay 1 / 1000 episodes, then delay 4 / 3000 episodes
                for case in CASES:
                    values, workloads = data[case]
                    # Average all fitted-agent and workload measurements for this descriptive comparison
                    means.append(float(matrix(values, workloads, scenario, algorithm, metric).mean()))
                
                # Report the change
                joint_changes.append({
                    "metric": metric, "scenario": scenario, "algorithm": algorithm,
                    "delay1_budget1000_mean": means[0], "delay4_budget3000_mean": means[1],
                    "joint_change_difference": means[1] - means[0],
                    "interpretation": "Joint delay/budget change; not an isolated startup-delay effect",
                })
    # Save adjusted pairwise tests and simultaneous confidence intervals
    write_csv(out / "statistical_comparisons.csv", comparisons)
    # Save controller means and both types of descriptive variability
    write_csv(out / "descriptive_statistics.csv", descriptive)
    # Save the descriptive changes between the two delay/budget combinations
    write_csv(out / "joint_setting_changes.csv", joint_changes)
    # Document the protocol, assumptions, correction families, and interpretation limits
    notes = {
        "scenarios": SCENARIOS, "cases": CASES,
        "primary_outcome": "total_cost; average_queue is secondary",
        "families": "Separate per analysis and metric: 90 workload comparisons, 84 training comparisons",
        "corrections": "Holm p-values; Bonferroni simultaneous 95% t confidence intervals",
        "workload_analysis": "Conditional on fitted agents; assumes independent workload traces",
        "training_analysis": "Independent-agent Welch/one-sample t approximation on fixed test traces; only 3 agents per RL method",
        "limitations": [
            "Neither analysis jointly estimates training and workload uncertainty.",
            "Three training seeds give imprecise estimates; t assumptions cannot be checked reliably.",
            "Zero-variance contrasts are degenerate approximations, not proof of certainty.",
            "No isolated delay effect is estimated: delay and training budget change together.",
            "To isolate delay, compare delays at the same budget with matched workload-generation settings.",
            "Workload IDs match across cases; confirm generator parameters were also identical.",
            "Familywise coverage relies on the individual t-interval assumptions.",
        ],
    }
    # Write metadata beside the CSV files for use in the report and reproducibility
    (out / "analysis_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(f"Results saved to {out}. Lower cost/queue is better; differences are A minus B.")
    print("Read analysis_notes.json before interpreting significance or cross-setting changes.")


# Parse command-line arguments only when this file is executed directly
if __name__ == "__main__":
    # Show the module explanation when the user requests --help
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/deep_comparison/test_runs.csv")
    parser.add_argument("--delay1", help="Optional separate delay-1 CSV; requires --delay4")
    parser.add_argument("--delay4", help="Optional separate delay-4 CSV; requires --delay1")
    parser.add_argument("--out", default="results/statistics")
    main(parser.parse_args())