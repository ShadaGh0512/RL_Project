"""Baseline controllers and a common runner for cloud autoscaling.

No extra dependencies. Run `python controllers.py` for a comparison.
Defaults are starting points, NOT tuned or claimed optimal baselines.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Protocol, Sequence

from environment import CloudAutoscalingEnv, Config


class Controller(Protocol):
    """Controllers receive observations, never the future workload."""

    # Clear any information the controller stored during a previous episode
    def reset(self) -> None: ...

    # Choose an action using the current observation and simulator settings
    def act(self, observation: dict, config: Config) -> int: ...


class FixedCapacityController:
    """Keep Config.initial_servers running for the whole episode.

    Choose a different initial_servers value to evaluate another fixed
    capacity. With the shared runner, this controller never scales.
    """

    def reset(self):
        # The fixed controller keeps no history or counters between steps
        pass

    def act(self, observation, config):
        # Keep the same number of servers regardless of demand or backlog
        return CloudAutoscalingEnv.KEEP


@dataclass
class ThresholdController:
    """Scale in response to recent demand and the current queue."""

    # High demand can trigger an add request when this ratio is exceeded
    upper_utilization: float = 0.8
    
    # Low demand counts toward removal when the ratio falls below this value
    lower_utilization: float = 0.3
    
    # A queue above this size can trigger an add request on its own
    queue_threshold: int = 10
    
    # Require this many consecutive low-demand decisions before removing a server
    low_patience: int = 3
    
    # Block scaling for this many decisions after a scale up or scale down
    cooldown_steps: int = 2

    def __post_init__(self):
        # Check both utilization thresholds when the controller is created
        for name in ("upper_utilization", "lower_utilization"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value)):
                raise ValueError(f"{name} must be a finite number")
            
        # Separate lower and upper thresholds to leave room for keeping capacity steady   
        if not 0 <= self.lower_utilization < self.upper_utilization <= 1:
            raise ValueError("Require 0 <= lower < upper <= 1")
        for name, minimum in (("queue_threshold", 0), ("low_patience", 1),
                              ("cooldown_steps", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        
        # Initialize the counters after the settings pass validation
        self.reset()

    def reset(self):
        self._low_streak = 0
        self._cooldown = 0
        self._first_decision = True

    def act(self, observation, config):
        # Use KEEP whenever the controller decides to hold server capacity steady
        keep = CloudAutoscalingEnv.KEEP
        
        # Hold capacity at the first decision because no prior arrivals are available
        if self._first_decision:
            self._first_decision = False
            return keep

        # Read the remaining startup timers for requested servers
        timers = observation["pending_timers"]
        
        # Timer-zero servers activate BEFORE the action in environment.step.
        active = observation["active_servers"] + sum(t == 0 for t in timers)
        pending = sum(t > 0 for t in timers)
        queue = observation["queue"]
        
        # Compare last step's arrivals with the capacity available for this step
        utilization = observation["last_arrivals"] / (active * config.capacity_per_server)

        # Count down the cooldown and clear the low-demand streak while scaling is blocked
        if self._cooldown > 0:
            self._cooldown -= 1
            self._low_streak = 0
            return keep
        
        # Wait for pending servers before requesting another capacity change
        if pending:
            self._low_streak = 0
            return keep

        # Check if the demand is high or low
        high = utilization > self.upper_utilization or queue > self.queue_threshold
        low = queue == 0 and utilization < self.lower_utilization
        
        if high:
            self._low_streak = 0
            
            # Add a server only if the pool has room. Start cooldown for later decisions
            if active < config.max_servers:
                self._cooldown = self.cooldown_steps
                return CloudAutoscalingEnv.ADD
        
        elif low:
            self._low_streak += 1

            # Remove a server once the low-demand streak is long enough and capacity is above the minimum.
            if self._low_streak >= self.low_patience and active > config.min_servers:
                self._low_streak = 0
                self._cooldown = self.cooldown_steps
                return CloudAutoscalingEnv.REMOVE
        else:
            self._low_streak = 0
        
        # Keep capacity if no scaling action met all of its conditions
        return keep


def run_simulation(controller: Controller, workload: Sequence[int],
                   config: Config | None = None):
    """Run one episode and return {'history': rows, 'summary': metrics}.

    Resets both the environment and controller on every call. Pass the same
    workload AND Config to compare controllers from identical conditions.
    For fixed-capacity tuning, vary initial_servers explicitly and report
    that baseline's different initial provisioning.
    """
    env = CloudAutoscalingEnv(workload, config)
    observation, _ = env.reset()
    controller.reset()
    terminated = truncated = False
    
    while not (terminated or truncated):
        action = controller.act(observation, env.config)
        observation, _, terminated, truncated, _ = env.step(action)
    
    return {"history": [row.copy() for row in env.history],
            "summary": env.summary()}


# Run this demonstration only when controllers.py is executed directly
if __name__ == "__main__":
    from workloads import generate_workload

    config = Config(initial_servers=3, startup_delay=1)
    print("Illustrative baselines (not tuned); both start with 3 servers.")
    
    for kind in ("steady", "periodic", "bursty"):
        workload = generate_workload(kind, steps=200, seed=42)
        
        for name, controller in (("fixed", FixedCapacityController()),
                                 ("threshold", ThresholdController())):
            result = run_simulation(controller, workload, config)
            m = result["summary"]
        
            print(f"{kind:8s} {name:9s} cost={m['total_cost']:8.1f} "
                  f"avg_queue={m['average_queue']:6.2f} "
                  f"final_queue={m['final_queue']:4d} "
                  f"scales={m['scaling_events']}")