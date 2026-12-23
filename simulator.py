"""Desktop controls: python simulator.py

Uses Matplotlib buttons, callbacks and a GUI timer.
"""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, Slider

from environment import CloudAutoscalingEnv, Config
from workloads import generate_workload
from controllers import FixedCapacityController, ThresholdController
from q_learning import QLearningAgent
from sarsa import SARSAAgent

# Resolve the default results directory
RESULTS = Path(__file__).resolve().parent / "results"

# Set the available startup delays and traffic patterns for the UI controls
DELAYS = (0, 1, 2, 4)
WORKLOADS = ("periodic", "steady", "bursty")

# Set the order of controller buttons, including the four learned policies
MODES = ("Manual", "Fixed Capacity", "Threshold", "Q-Learning", "SARSA", "DQN", "Double DQN")
# Map tabular controller names to checkpoint prefixes and loader classes
TABULAR = {"Q-Learning": ("q_learning", QLearningAgent), "SARSA": ("sarsa", SARSAAgent)}


@dataclass
# Describe one experiment case, including its checkpoint filename convention
class Case:
    folder: Path
    config: Config
    steps: int
    baseline: dict
    seeds: tuple
    episodes: int
    layout: str

    # Build the expected model filename for this experiment type
    def checkpoint(self, prefix, scenario, delay, seed):
        # Startup-delay checkpoints include the delay in their JSON filename
        if self.layout == "startup":
            name = f"{prefix}_{scenario}_delay{delay}_seed{seed}.json"
        # Budget checkpoints include the cumulative number of training episodes
        elif self.layout == "budget":
            name = f"{prefix}_{scenario}_seed{seed}_ep{self.episodes}.json"
        # Deep checkpoints include delay and budget and use PyTorch files
        elif self.layout == "deep":
            name = f"{prefix}_{scenario}_delay{delay}_seed{seed}_ep{self.episodes}.pt"
        else:
            name = f"{prefix}_{scenario}_seed{seed}.json"
        # Resolve the checkpoint inside this experiment’s models directory
        return self.folder / "models" / name


class ExperimentCatalog:
    """Resolve checkpoints only from completed, compatible experiment cases."""

    def __init__(self, results_dir):
        # Expand a user-home shortcut and convert the supplied location to an absolute path
        path = Path(results_dir).expanduser().resolve()

        # Treat a folder containing experiment metadata as an explicitly selected experiment
        self.explicit = path if (path / "experiment_config.json").is_file() else None
        # Use the parent of an explicit experiment as the root for sibling searches
        self.root = path.parent if self.explicit else path

    def folders(self, delay):
        # Build an ordered list of experiment folders to search for this delay
        names = []
        # Prefer the training-budget experiment for four-step startup
        if delay == 4:
            names.append("training_budget")
        # Prefer the original comparison for one-step startup
        if delay == 1:
            names.append("comparison")
        # Search startup-delay and deep-comparison outputs
        names.extend(("startup_delay", f"deep_comparison_delay{delay}",
                      "deep_comparison", "comparison"))
        # Search an explicitly supplied experiment before the standard folder names
        paths = ([self.explicit] if self.explicit else []) + [self.root / n for n in names]
        # Remove duplicate paths while preserving search priority
        return list(dict.fromkeys(paths))

    def cases(self, scenario, delay):
        # Collect matching cases in the same priority order as the searched folders
        found = []
        # Inspect each candidate experiment’s metadata
        for folder in self.folders(delay):
            path = folder / "experiment_config.json"
            if not path.is_file():
                continue
            try:
                meta = json.loads(path.read_text(encoding="utf-8-sig"))
                # Smoke results are not trained policies for the final demo
                if meta.get("quick_mode"):
                    continue
                steps = int(meta["steps"])
                if steps <= 0:
                    raise ValueError("nonpositive horizon")
                # Handle deep-comparison metadata, which lists completed workload-and-delay cases
                if "completed_cases" in meta:
                    for item in meta["completed_cases"]:
                        # Keep only deep cases matching the traffic pattern and delay selected in the UI
                        if item["scenario"] != scenario or int(item["startup_delay"]) != delay:
                            continue
                        # Recreate and validate the environment settings for this case
                        config = Config(**item["environment"])
                        # Skip an ordinary experiment whose startup delay does not match
                        if config.startup_delay != delay:
                            raise ValueError("inconsistent deep delay metadata")
                        found.append(Case(folder, config, steps, item["baseline_parameters"],
                                          tuple(item["agent_seeds"]), int(item["training_budget"]), "deep"))
                    continue
                # Handle startup-delay metadata, which records each completed delay separately
                if "base_environment" in meta and "completed_delays" in meta:
                    # Skip delays that this startup-delay experiment has not completed
                    if delay not in meta["completed_delays"]:
                        continue
                    # Look up the baseline settings for this particular delay and workload
                    baseline = meta["baseline_parameters"].get(str(delay), {}).get(scenario)
                    if baseline is None:
                        continue
                    # Apply the selected delay to the startup experiment’s base configuration
                    config = replace(Config(**meta["base_environment"]), startup_delay=delay)
                    found.append(Case(folder, config, steps, baseline, tuple(meta["agent_seeds"]),
                                      int(meta["training_episodes"]), "startup"))
                    continue
                # Handle ordinary comparisons and training-budget experiments
                config = Config(**meta["environment"])
                if config.startup_delay != delay:
                    continue
                baseline = meta["baseline_parameters"].get(scenario)
                if baseline is None:
                    continue
                # Build a case for each saved budget, preferring the longest training run
                if "training_budgets" in meta:
                    # Prefer longest saved training checkpoint, then earlier ones
                    for budget in sorted(meta["training_budgets"], reverse=True):
                        found.append(Case(folder, config, steps, baseline, tuple(meta["agent_seeds"]),
                                          int(budget), "budget"))
                else:
                    found.append(Case(folder, config, steps, baseline, tuple(meta["agent_seeds"]),
                                      int(meta["training_episodes"]), "comparison"))

            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"Skipping invalid metadata {path}: {exc}")
        return found


class SimulationUI:
    WORKLOADS = WORKLOADS

    def __init__(self, kind="periodic", seed=42, results_dir=RESULTS, delay=1):
        # Validate the requested starting workload and startup delay
        if kind not in WORKLOADS or delay not in DELAYS:
            raise ValueError("Unsupported workload or startup delay")
        
        # Remember the selected scenario and deterministic workload seed
        self.kind, self.seed, self.delay = kind, seed, delay
        # Create the helper that searches metadata and checkpoint locations
        self.catalog = ExperimentCatalog(results_dir)
        self.running = False
        self.mode = "Manual"
        # Refresh the policies available for the current workload and delay
        self.load_policies()
        # Start a fresh simulator episode with the current controller and settings
        self.new_episode()
        self.message = self.ready_message()

        # Create the desktop window
        self.fig = plt.figure(figsize=(13.2, 8.0), facecolor="white")
        self.fig.canvas.manager.set_window_title("Cloud Autoscaling Simulator")
        self.title = self.fig.suptitle("", fontsize=17, y=.965)
        self.pool_ax = self.fig.add_axes([.08, .73, .85, .16])
        self.chart_ax = self.fig.add_axes([.08, .385, .85, .28])
        self.status = self.fig.text(.08, .295, "", fontsize=10, va="top")
        self.source_text = self.fig.text(.08, .22, "", fontsize=9, color="#475569")
        self.fig.text(.045, .190, "Controller (gray = unavailable)", fontsize=9, weight="bold")
        self.fig.text(.045, .015, "Green = active | Amber = starting | Gray = off  •  "
                      "Changing controller, traffic or delay starts a fresh episode.", fontsize=9)

        # Keep widget references alive and store controller buttons separately
        self.buttons = {}
        self.mode_buttons = {}
        # Create one directly selectable button per controller
        for i, mode in enumerate(MODES):
            button = Button(self.fig.add_axes([.045 + i * .131, .135, .123, .046]),
                            mode, color="#e2e8f0", hovercolor="#dbeafe")
            button.label.set_fontsize(9)
            button.on_clicked(lambda event, m=mode: self.select_mode(m))
            self.mode_buttons[mode] = button

        # Define the playback, manual action, reset, workload, and delay controls
        specs = [
            ("run", "Run", self.toggle_run, "#a9ddb1"),
            ("step", "Step", self.single_step, "#dce8f5"),
            ("add", "Add server", lambda e: self.manual_action(2), "#a9ddb1"),
            ("remove", "Remove server", lambda e: self.manual_action(0), "#f4b6b6"),
            ("reset", "Reset", self.reset, "#b9ddf1"),
            ("workload", "Traffic", self.toggle_workload, "#f3ddb6"),
            ("delay", "Delay", self.toggle_delay, "#dcc6ee"),
        ]
        # Create the action buttons and connect each to its handler
        for i, (key, label, callback, color) in enumerate(specs):
            button = Button(self.fig.add_axes([.045 + i * .131, .081, .123, .046]),
                            label, color=color, hovercolor="#eeeeee")
            button.label.set_fontsize(9)
            button.on_clicked(callback)
            self.buttons[key] = button

        # Let users set the wall-clock pause between simulation steps
        self.speed = Slider(self.fig.add_axes([.20, .045, .62, .018]),
                            "Seconds / step", .2, 2., valinit=.8, valstep=.1)
        
        # Use a Matplotlib timer, initially set to 800 milliseconds per step
        self.timer = self.fig.canvas.new_timer(interval=800)
        self.timer.add_callback(self.on_timer)
        self.speed.on_changed(self.update_speed)

        # Stop playback when the desktop window closes
        self.fig.canvas.mpl_connect("close_event", self.close)
        self.draw()

    def load_policies(self):
        # Find experiment cases matching the current workload and startup delay
        cases = self.catalog.cases(self.kind, self.delay)
        chosen = cases[0] if cases else None
        self.config = chosen.config if chosen else Config(initial_servers=3, startup_delay=self.delay)
        self.steps = chosen.steps if chosen else 200
        self.baseline = chosen.baseline if chosen else {}

        # Read the validation-selected fixed capacity, falling back to the initial server count
        self.fixed_servers = int(self.baseline.get("fixed_initial_servers", self.config.initial_servers))

        if not self.config.min_servers <= self.fixed_servers <= self.config.max_servers:
            self.fixed_servers = self.config.initial_servers

        # Always offer manual, fixed-capacity, and threshold control
        self.policies = {"Manual": None, "Fixed Capacity": FixedCapacityController(),
                         "Threshold": ThresholdController(**self.baseline.get("threshold", {}))}
        # Prepare descriptions of each controller’s settings or saved model
        self.sources = {"Manual": "Manual commands (no learned model)",
                        "Fixed Capacity": f"{self.fixed_servers} initial servers; no scaling",
                        "Threshold": "Validation-tuned thresholds" if "threshold" in self.baseline else "Default thresholds (demo)"}
        if chosen:
            self.sources["Fixed Capacity"] += f" | {chosen.folder.name}"
            self.sources["Threshold"] += f" | {chosen.folder.name}"
        else:
            self.sources["Fixed Capacity"] += " (untuned demo)"
        # Track model-loading errors and checkpoint paths for later reset operations
        self.errors = {}
        self.model_paths = {}
        # Only combine cases with matching environment settings and episode lengths
        compatible = [case for case in cases if case.config == self.config and case.steps == self.steps]
        # Load JSON tabular models from compatible non-deep cases
        for mode, (prefix, cls) in TABULAR.items():
            self.load_model(mode, prefix, cls, [c for c in compatible if c.layout != "deep"])
        # Find compatible deep cases before attempting the optional deep-agent import
        deep_cases = [c for c in compatible if c.layout == "deep"]
        if deep_cases:
            try:
                from deep_rl_agents import DQNAgent, DoubleDQNAgent
            # Keep the remaining UI usable if the deep-agent dependencies cannot be loaded
            except (ImportError, OSError) as exc:
                self.errors.update({mode: "Deep RL unavailable: install PyTorch / check deep_rl_agents.py"
                                    for mode in ("DQN", "Double DQN")})
                print(f"Deep RL unavailable: {exc}")
            else:
                self.load_model("DQN", "dqn", DQNAgent, deep_cases)
                self.load_model("Double DQN", "double_dqn", DoubleDQNAgent, deep_cases)
        # Provide an explanation for every controller that could not be loaded
        for mode in MODES:
            if mode not in self.policies:
                self.errors.setdefault(mode, f"No compatible {mode} checkpoint for {self.kind}, delay {self.delay}.")
        
        # Fall back to Manual if the previous selection is unavailable in this case
        if self.mode not in self.policies:
            self.mode = "Manual"

    def load_model(self, mode, prefix, cls, cases):
        # Try compatible cases in priority order until a checkpoint loads
        for case in cases:
            for seed in case.seeds:
                path = case.checkpoint(prefix, self.kind, self.delay, seed)
                # Skip paths that have no metadata file or checkpoint file
                if not path.is_file():
                    continue
                try:
                    if case.layout == "deep":
                        policy = cls.load(path, device="cpu")
                        # Check that a deep checkpoint was trained with this simulator configuration
                        if policy.environment_config != self.config:
                            raise ValueError("Checkpoint environment does not match")
                        # Put the neural network in evaluation mode
                        policy.online.eval()
                    else:
                        # Load the tabular model with a reproducible tie-breaking seed
                        policy = cls.load(path, seed=self.seed)
                    # Register the loaded policy and remember its path and source description
                    self.policies[mode] = policy
                    self.model_paths[mode] = (path, cls, case.layout)
                    self.sources[mode] = f"{case.folder.name} | {case.episodes:,} training episodes | model seed {seed}"
                    return
                # Report a failed checkpoint and allow the search to continue
                except Exception as exc:
                    print(f"Could not load {path}: {exc}")
                    self.errors[mode] = f"Cannot load {mode} checkpoint; see terminal."

    def stop(self):
        self.running = False
        # Allow stopping during initialization, before the GUI timer exists
        if hasattr(self, "timer"):
            self.timer.stop()

    def new_episode(self):
        self.stop()
        # Start fixed-capacity mode at its selected count and other modes at the experiment’s count
        config = replace(self.config, initial_servers=self.fixed_servers) if self.mode == "Fixed Capacity" else self.config
        
        # Regenerate the seeded trace and clear the simulator’s episode state
        self.env = CloudAutoscalingEnv(generate_workload(self.kind, steps=self.steps, seed=self.seed), config)
        policy = self.policies[self.mode]
        
        # Reset counters in the rule-based controllers
        if self.mode in ("Fixed Capacity", "Threshold"):
            policy.reset()
        # Reload tabular policies so reset also restores their tie-breaking random state
        elif self.mode in TABULAR:
            path, cls, _ = self.model_paths[self.mode]
            self.policies[self.mode] = cls.load(path, seed=self.seed)

    def ready_message(self):
        # Count how many of the four learned controllers are currently available
        available = sum(m in self.policies for m in MODES[3:])
        return f"Ready | {available}/4 learned models available for this case."

    def select_mode(self, mode):
        # Show the reason an unavailable controller cannot be selected
        if mode not in self.policies:
            self.message = self.errors.get(mode, "Controller unavailable.")
            self.draw()
            return
        # Avoid restarting an episode when the currently selected controller is clicked again
        if mode == self.mode:
            return
        self.mode = mode
        # Start a fresh simulator episode with the current controller and settings
        self.new_episode()
        self.message = "Controller changed | fresh episode."
        self.draw()

    def toggle_mode(self, event=None):
        # Cycle through only the controller modes with available policies
        modes = [m for m in MODES if m in self.policies]
        self.select_mode(modes[(modes.index(self.mode) + 1) % len(modes)])

    def change_case(self, kind, delay):
        self.stop()
        previous = self.mode
        self.kind, self.delay = kind, delay
        # Refresh the policies available for the current workload and delay
        self.load_policies()
        # Start a fresh simulator episode with the current controller and settings
        self.new_episode()
        self.message = (f"{previous} unavailable here; switched to Manual."
                        if previous != self.mode else self.ready_message())
        self.draw()

    def toggle_workload(self, event=None):
        # Cycle the workload while keeping the current startup delay
        self.change_case(WORKLOADS[(WORKLOADS.index(self.kind) + 1) % len(WORKLOADS)], self.delay)

    def toggle_delay(self, event=None):
        # Cycle the startup delay while keeping the current workload
        self.change_case(self.kind, DELAYS[(DELAYS.index(self.delay) + 1) % len(DELAYS)])

    def reset(self, event=None):
        # Start a fresh simulator episode with the current controller and settings
        self.new_episode()
        self.message = self.ready_message()
        self.draw()

    def toggle_run(self, event=None):
        if self.env.t >= len(self.env.workload):
            self.message = "Episode finished. Click Reset to run again."
        # Pause an active run, or start playback when the episode is ready
        elif self.running:
            self.stop()
        else:
            self.running = True
            self.timer.start()
        self.draw()

    # Advance one simulation step on each timer event while running
    def on_timer(self):
        if self.running:
            self.advance()

    # Pause automatic playback before advancing one step
    def single_step(self, event=None):
        self.stop()
        self.advance()

    def manual_action(self, action):
        # Require Manual mode for the Add and Remove buttons.
        if self.mode != "Manual":
            self.message = "Switch to Manual mode to add or remove a server yourself."
            self.draw()
            return
        self.advance(action)
        if self.running:
            self.timer.stop()
            self.timer.start()

    def advance(self, action=None):
        if self.env.t >= len(self.env.workload):
            self.stop()
            self.message = "Episode finished. Click Reset to run again."
            self.draw()
            return
        # Reject explicitly supplied manual actions outside Manual mode
        if action is not None and self.mode != "Manual":
            return
        # Ask the selected controller for an action when no manual action was supplied
        if action is None:
            policy = self.policies[self.mode]
            if self.mode == "Manual":
                action = self.env.KEEP
            # Give rule-based controllers the full observation dictionary
            elif self.mode in ("Threshold", "Fixed Capacity"):
                action = policy.act(self.env._observation(), self.env.config)
            else:
                # Both neural and tabular agents accept the same tabular state
                action = policy.choose_action(self.env.tabular_state(), training=False)
        # Apply the action and read its outcome and episode-end flags
        _, _, terminated, truncated, info = self.env.step(action)
        # Translate the action ID into a readable status message
        label = {0: "Remove", 1: "Keep", 2: "Add"}[int(action)]
        self.message = label if info["action_applied"] else f"{label}: server limit reached"
        # Stop the timer when the simulator reports that the episode has ended
        if terminated or truncated:
            self.stop()
            self.message += " | Episode complete; Reset to restart."
        self.draw()

    def update_speed(self, value):
        # Convert slider seconds to the timer’s millisecond interval
        self.timer.interval = round(value * 1000)

    def draw(self):
        # Read the current simulator state while refreshing the figure
        e = self.env
        self.buttons["run"].label.set_text("Pause" if self.running else "Run")
        self.buttons["workload"].label.set_text(f"Traffic: {self.kind.title()}")
        self.buttons["delay"].label.set_text(f"Delay: {self.delay} steps")
        self.title.set_text(f"Cloud Autoscaling | {self.kind.title()} | {self.mode} | Delay {self.delay} | Seed {self.seed}")
        # Highlight the selected controller and gray out unavailable ones
        for mode, button in self.mode_buttons.items():
            enabled = mode in self.policies
            color = "#a9ddb1" if mode == self.mode else "#dce8f5" if enabled else "#e5e7eb"
            button.color = color
            button.hovercolor = "#c5e2f6" if enabled else color
            button.ax.set_facecolor(color)
            button.label.set_color("#1f2937" if enabled else "#9ca3af")
            button.label.set_weight("bold" if mode == self.mode else "normal")

        # Clear and redraw the server slots, showing active, starting, and off states
        ax = self.pool_ax
        ax.clear()
        ax.set_xlim(0, e.config.max_servers)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title(f"Server pool  |  Active: {e.active_servers}  |  Starting: {len(e.pending)}", loc="left", fontsize=11)
        
        # Build one colored entry per server slot
        states = [("Active", "#9bd5b0")] * e.active_servers
        states += [("Ready next step" if t == 0 else f"Starts in {t+1} steps", "#f1cf83")
                   for t in sorted(e.pending)]
        states += [("Off", "#dddddd")] * (e.config.max_servers - len(states))
        
        # Draw each server rectangle and its status label
        for i, (label, color) in enumerate(states):
            ax.add_patch(Rectangle((i + .06, .13), .88, .7, facecolor=color,
                                   edgecolor="#555555", lw=1.3))
            ax.text(i + .5, .6, f"Server {i+1}", ha="center", weight="bold")
            ax.text(i + .5, .35, label, ha="center", fontsize=9)

        # Plot all executed steps from the simulator history
        ax = self.chart_ax
        ax.clear()
        rows = e.history
        for key, label, color in (("arrivals", "Arrivals / step", "#377eb8"),
                                  ("capacity", "Capacity / step", "#35965c"),
                                  ("queue", "Queued requests", "#e69f00")):
            ax.plot([r["step"] + 1 for r in rows], [r[key] for r in rows],
                    label=label, color=color, linewidth=1.8)
        # Expand the chart bounds to include the current episode history
        ax.set_xlim(0, max(20, e.t + 2))
        ax.set_ylim(0, max(10, max((max(r["arrivals"], r["capacity"], r["queue"])
                                  for r in rows), default=0) * 1.15))
        ax.set_xlabel("Simulation step")
        ax.set_ylabel("Request count")
        ax.grid(alpha=.2)
        ax.legend(loc="upper left", fontsize=8)

        # Refresh the cost breakdown, request counts, and model-source description
        m = e.summary()
        # Calculate the share of arrived requests completed so far
        completion = f"{100 * m['total_completed'] / m['total_arrivals']:.2f}%" if m["total_arrivals"] else "—"
        self.status.set_text(
            f"Step {e.t}/{len(e.workload)} | Queue: {e.queue} | Completed: {m['total_completed']} "
            f"({completion}) | Total cost: {m['total_cost']:.1f} | Scaling events: {m['scaling_events']}\n"
            f"Server cost: {m['total_server_cost']:.1f} | Queue cost: {m['total_queue_cost']:.1f} | "
            f"Scaling cost: {m['total_scaling_cost']:.1f}\n{self.message}")
        self.source_text.set_text(f"Policy: {self.sources[self.mode]}")
        # Request a redraw when the GUI event loop is ready
        self.fig.canvas.draw_idle()

    def close(self, event=None):
        self.stop()

    def show(self):
        # Display the window and process GUI events
        plt.show()


if __name__ == "__main__":
    # Read the results location, initial delay, workload, and demo seed
    parser = argparse.ArgumentParser(description="Autoscaling desktop demo")
    parser.add_argument("--results", type=Path, default=RESULTS, help="Results root or explicit experiment folder")
    parser.add_argument("--delay", type=int, choices=DELAYS, default=1)
    parser.add_argument("--workload", choices=WORKLOADS, default="periodic")
    parser.add_argument("--seed", type=int, default=42, help="Workload and tabular tie-breaking seed")
    args = parser.parse_args()
    SimulationUI(kind=args.workload, seed=args.seed, results_dir=args.results, delay=args.delay).show()