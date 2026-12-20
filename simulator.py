"""Desktop controls: python simulator.py

Uses Matplotlib buttons, callbacks and a GUI timer.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, Slider

from environment import CloudAutoscalingEnv, Config
from workloads import generate_workload
from controllers import ThresholdController
from q_learning import QLearningAgent
from sarsa import SARSAAgent


# Resolve the default results directory relative to this script
RESULTS = Path(__file__).resolve().parent / "results" / "comparison"


class SimulationUI:
    # Set the order used by the Traffic button
    WORKLOADS = ("periodic", "steady", "bursty")

    def __init__(self, kind="periodic", seed=42, results_dir=RESULTS):
        # Store the current traffic pattern and the seed used to reproduce its trace
        self.kind, self.seed = kind, seed
        self.results_dir = Path(results_dir)
        
        # Look for experiment metadata in the selected results directory
        config_path = self.results_dir / "experiment_config.json"
        self.experiment = (json.loads(config_path.read_text(encoding="utf-8"))
                           if config_path.is_file() else {})
        
        # Use the experiment settings when available and demo defaults otherwise
        self.steps = self.experiment.get("steps", 200)
        self.config = Config(**self.experiment.get(
            "environment", {"initial_servers": 3, "startup_delay": 1}
        ))

        # Create a simulator for the selected trace and configuration
        self.env = CloudAutoscalingEnv(
            generate_workload(kind, steps=self.steps, seed=seed), self.config
        )
        self.running = False
        self.mode = "Manual"
        
        # Load controllers for the current traffic pattern
        self.load_policies()
        self.message = self.ready_message()

        # Create the window and reserve separate areas for the server pool and chart
        self.fig = plt.figure(figsize=(11, 7))
        self.fig.canvas.manager.set_window_title("Cloud Autoscaling Simulator")
        self.title = self.fig.suptitle("", fontsize=16)
        self.pool_ax = self.fig.add_axes([.08, .66, .85, .22])
        self.chart_ax = self.fig.add_axes([.08, .34, .85, .25])
        self.status = self.fig.text(.08, .23, "", fontsize=10)
        self.instructions = self.fig.text(
            .08, .025, "Manual mode: timed steps keep capacity between your clicks. "
            "Green = active | Amber = starting | Gray = off", fontsize=9)

        self.buttons = {}  # Keep widgets alive so callbacks remain connected.
        
        # Pair each button’s label and color with its click handler
        specs = [
            ("run", "Run", self.toggle_run, "#a9ddb1"),
            ("step", "Step", self.single_step, "#dce8f5"),
            ("add", "Add server", lambda event: self.manual_action(2), "#a9ddb1"),
            ("remove", "Remove server", lambda event: self.manual_action(0), "#f4b6b6"),
            ("reset", "Reset", self.reset, "#b9ddf1"),
            ("mode", "Manual", self.toggle_mode, "#dcc6ee"),
            ("workload", kind.title(), self.toggle_workload, "#f3ddb6"),
        ]
        
        # Place the buttons evenly along the bottom and connect their callbacks
        for i, (key, label, callback, color) in enumerate(specs):
            axis = self.fig.add_axes([.045 + i * .131, .13, .123, .055])
            button = Button(axis, label, color=color, hovercolor="#eeeeee")
            button.on_clicked(callback)
            self.buttons[key] = button

        # Set up a playback slider in seconds per simulation step
        self.speed = Slider(self.fig.add_axes([.18, .075, .62, .025]),
                            "Seconds / step", .2, 2., valinit=.8, valstep=.1)
        
        # Create a timer using milliseconds. Match the slider’s initial value
        self.timer = self.fig.canvas.new_timer(interval=800)
        self.timer.add_callback(self.on_timer)
        self.speed.on_changed(self.update_speed)
        self.fig.canvas.mpl_connect("close_event", self.close)
        self.draw()

    def load_policies(self):
        # Retrieve the threshold settings selected for this workload
        baseline = self.experiment.get("baseline_parameters", {}).get(self.kind, {})
        self.controller = ThresholdController(**baseline.get("threshold", {}))
        self.policies = {"Manual": None, "Threshold": self.controller}
        
        # Use the first recorded training seed to choose demo checkpoints
        agent_seed = self.experiment.get("agent_seeds", [42])[0]
        for label, prefix, agent_type in (
            ("Q-learning", "q_learning", QLearningAgent),
            ("SARSA", "sarsa", SARSAAgent),
        ):
            path = self.results_dir / "models" / f"{prefix}_{self.kind}_seed{agent_seed}.json"
            if path.is_file():
                self.policies[label] = agent_type.load(path, seed=self.seed)
        if self.mode not in self.policies:
            self.mode = "Manual"

    def ready_message(self):
        # Identify which learned modes are unavailable for this workload
        missing = [mode for mode in ("Q-learning", "SARSA") if mode not in self.policies]
        if missing:
            return f"Missing {' and '.join(missing)} models. Run python experiments.py."
        return "Ready. Use the mode button to select a controller."

    def toggle_run(self, event=None):
        # Require a reset before advancing beyond the end of the trace
        if self.env.t >= len(self.env.workload):
            self.message = "Episode finished. Click Reset to run again."
            self.draw()
            return
        
        # Switch between running and paused playback
        self.running = not self.running
        
        # Handle the action that depends on timed playback being enabled
        if self.running:
            self.timer.start()
        else:
            self.timer.stop()
        self.draw()

    def on_timer(self):
        # Handle the action that depends on timed playback being enabled
        if self.running:
            self.advance()

    # Pause playback before advancing exactly one simulation step
    def single_step(self, event=None):
        # Pause timed playback
        self.running = False
        self.timer.stop()
        self.advance()

    def manual_action(self, action):
        # Only allow the manual add and remove buttons in Manual mode
        if self.mode != "Manual":
            self.message = "Switch to Manual mode to add or remove a server yourself."
            self.draw()
            return
        self.advance(action)
        
        # Handle the action that depends on timed playback being enabled
        if self.running:
            self.timer.stop()
            self.timer.start()  # Next timed step waits one full interval.

    def advance(self, action=None):
        # Require a reset before advancing beyond the end of the trace
        if self.env.t >= len(self.env.workload):
            # Pause timed playback
            self.running = False
            self.timer.stop()
            self.message = "Episode finished. Click Reset to run again."
            self.draw()
            return

        # Choose an action automatically when a button did not supply one
        if action is None:
            policy = self.policies[self.mode]
            
            # Let timed steps keep the existing capacity in Manual mode
            if self.mode == "Manual":
                action = self.env.KEEP
            
            # Give the threshold rule the raw observation and simulator settings
            elif self.mode == "Threshold":
                action = policy.act(self.env._observation(), self.env.config)
            else:
                # Use the same binned state as training and disable exploration in the demo
                action = policy.choose_action(self.env.tabular_state(), training=False)
        
        # Apply the action and read the episode flag and action details
        _, _, done, _, info = self.env.step(action)
        label = {0: "Remove", 1: "Keep", 2: "Add"}[action]
        self.message = label if info["action_applied"] else f"{label}: server limit reached"
        
        # Stop automatic playback once the final trace step is complete
        if done:
            self.running = False
            self.timer.stop()
            self.message += " | Episode complete; Reset to restart."
        self.draw()

    def reset(self, event=None):
        self.running = False
        self.timer.stop()
        
        # Clear the episode so the current trace can be replayed
        self.env.reset()  # Replay the same trace for reproducibility.
        
        # Load controllers for the current traffic pattern
        self.load_policies()
        self.message = self.ready_message()
        self.draw()

    def toggle_mode(self, event=None):
        # Cycle through the available modes and wrap back to the first on
        modes = list(self.policies)
        self.mode = modes[(modes.index(self.mode) + 1) % len(modes)]
        
        # Clear threshold counters when the controller changes
        self.controller.reset()
        self.message = "Controller changed. Separate fresh runs are needed for fair comparisons."
        self.draw()

    def toggle_workload(self, event=None):
        # Find the current traffic pattern and select the next one in the cycle
        index = self.WORKLOADS.index(self.kind)
        kind = self.WORKLOADS[(index + 1) % len(self.WORKLOADS)]
        
        # Keep the trace length and seed when generating a new traffic pattern
        workload = generate_workload(kind, steps=self.steps, seed=self.seed)
        self.running = False
        self.timer.stop()
        
        # Create a simulator for the selected trace and configuration
        self.env = CloudAutoscalingEnv(workload, self.env.config)
        self.kind = kind
        
        # Load controllers for the current traffic pattern
        self.load_policies()
        self.message = self.ready_message()
        self.draw()

    def update_speed(self, value):
        self.timer.interval = round(value * 1000)

    def draw(self):
        # Read the current simulator state while refreshing the display
        e = self.env

        # Update the labels to show playback, controller, and traffic settings
        self.buttons["run"].label.set_text("Pause" if self.running else "Run")
        self.buttons["mode"].label.set_text(self.mode)
        self.buttons["workload"].label.set_text(f"Traffic: {self.kind.title()}")
        self.title.set_text(f"Cloud Autoscaling | {self.kind.title()} traffic | Seed {self.seed}")
        
        # Clear and redraw the server pool using one slot per possible server
        ax = self.pool_ax
        ax.clear()
        ax.set_xlim(0, e.config.max_servers)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title("Server pool", loc="left", fontsize=11)
        
        # Show active servers first, then starting servers, then unused slots
        states = [("Active", "#9bd5b0")] * e.active_servers
        
        # A timer at zero means the server activates at the beginning of the next step
        states += [("Ready next step" if t == 0 else f"Starts in {t+1} steps", "#f1cf83")
                   for t in sorted(e.pending)]
        states += [("Off", "#dddddd")] * (e.config.max_servers - len(states))
        
        # Draw and label one rectangle per server slot
        for i, (label, color) in enumerate(states):
            ax.add_patch(Rectangle((i + .06, .13), .88, .7,
                                   facecolor=color, edgecolor="#555555", lw=1.3))
            ax.text(i + .5, .6, f"Server {i+1}", ha="center", weight="bold")
            ax.text(i + .5, .35, label, ha="center", fontsize=9)

        # Redraw the chart from the history of completed simulation steps
        ax = self.chart_ax
        ax.clear()
        rows = e.history
        
        # Plot request arrivals, available capacity, and remaining backlog
        for key, label, color in (("arrivals", "Arrivals / step", "#377eb8"),
                                   ("capacity", "Capacity / step", "#35965c"),
                                   ("queue", "Queued requests", "#e69f00")):
            ax.plot([r["step"] + 1 for r in rows], [r[key] for r in rows],
                    label=label, color=color, linewidth=1.8)
        ax.set_xlim(0, max(20, e.t + 2))
        ax.set_ylim(bottom=0, top=max(10, max(
            (max(r["arrivals"], r["capacity"], r["queue"]) for r in rows), default=0) * 1.15))
        ax.set_xlabel("Simulation step")
        ax.set_ylabel("Request count")
        ax.grid(alpha=.2)
        ax.legend(loc="upper left", fontsize=8)
        
         # Display the current backlog, completed requests, total cost, and latest message
        m = e.summary()
        self.status.set_text(
            f"Step {e.t}/{len(e.workload)} | Queue: {e.queue} | Completed: {m['total_completed']} | "
            f"Total cost: {m['total_cost']:.1f}\n{self.message}")
        self.fig.canvas.draw_idle()

    def close(self, event=None):
        self.running = False
        self.timer.stop()

    def show(self):
        plt.show()

# Start the interface when this script is run directly
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autoscaling desktop demo")
    parser.add_argument("--results", type=Path, default=RESULTS,
                        help="Directory produced by experiments.py")
    
    # Read the chosen results directory and start the simulator
    args = parser.parse_args()
    ui = SimulationUI(results_dir=args.results)
    ui.show()