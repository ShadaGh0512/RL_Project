"""Small, dependency-free cloud autoscaling simulator.

One step has a fixed duration. Workload values and server capacity are
requests per step; costs are illustrative units, not actual cloud prices.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Sequence
import math


@dataclass(frozen=True)
class Config:
    """Store the simulator settings and validate them at creation."""
    min_servers: int = 1
    max_servers: int = 5
    initial_servers: int = 1
    capacity_per_server: int = 10
    
    # Set how many steps a newly requested server takes to become active
    startup_delay: int = 0
    
    # Charge this amount per active or pending server per step
    server_cost: float = 1.0
    
    # Charge this amount per request left in the queue after service
    queue_cost: float = 0.2
    
    # Charge this amount when a server is successfully added or removed
    scaling_cost: float = 0.5

    def __post_init__(self):
        for name in ("min_servers", "max_servers", "initial_servers",
                     "capacity_per_server", "startup_delay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")
        
        if not 1 <= self.min_servers <= self.initial_servers <= self.max_servers:
            raise ValueError("Require 1 <= min <= initial <= max servers")
        
        if self.capacity_per_server <= 0 or self.startup_delay < 0:
            raise ValueError("Capacity must be positive; delay must be nonnegative")
        
        # Check each cost weight before using it to calculate rewards
        for name in ("server_cost", "queue_cost", "scaling_cost"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


class CloudAutoscalingEnv:
    """Simulate a fixed-length request trace with one shared queue.

    Each step activates ready servers, applies a scaling action, adds
    arrivals, processes requests, and calculates the resulting cost.

    The simulator stores aggregate request counts. The controller observes
    previous arrivals and the current backlog. The binned state used by
    the agents is an approximation of the full simulator state.
    """

    # Share these action IDs with the controllers and learning agents
    REMOVE, KEEP, ADD = 0, 1, 2

    def __init__(self, workload: Sequence[int], config: Config | None = None):
        self.config = config or Config()
        
        # Store a fixed copy of the trace so reset() can replay the same arrivals
        self.workload = tuple(workload)
        
        if not self.workload:
            raise ValueError("workload must contain at least one step")
        
        if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 0
               for x in self.workload):
            raise ValueError("workload must contain nonnegative integer arrivals")
        
        # Initialize the server pool, queue, and episode metrics
        self.reset()

    def reset(self):
        """Reset the same trace; return (observation, info).

        Randomness belongs in the workload generator. Give every controller
        the same trace for paired comparisons; use new traces for testing.
        """
        self.t = 0
        self.active_servers = self.config.initial_servers
        self.pending = []
        self.queue = 0
        self.last_arrivals = 0
        self.total_arrivals = 0
        self.total_completed = 0
        self.total_server_cost = 0.0
        self.total_queue_cost = 0.0
        self.total_scaling_cost = 0.0
        self.total_reward = 0.0
        self.scaling_events = 0
        self.history = []
        return self._observation(), {"horizon": len(self.workload)}

    def _observation(self):
        # Return the information available before the controller chooses an action
        return {
            "active_servers": self.active_servers,
            "pending_timers": tuple(sorted(self.pending)),
            "queue": self.queue,
            "last_arrivals": self.last_arrivals,
            "steps_remaining": len(self.workload) - self.t,
        }

    def tabular_state(self, queue_edges=(0, 10, 30, 60),
                      demand_edges=(0, 10, 20, 40)):
        """Return a hashable approximate state for a Q-table.

        Each edge is an inclusive upper bound: (0,10,30,60) produces
        categories 0, 1-10, 11-30, 31-60, and >60. Horizon is omitted
        to keep the table small. Pending timers preserve startup progress.
        """
        def bucket(value, edges):
            if any(not math.isfinite(e) or e < 0 for e in edges) or any(
                    a >= b for a, b in zip(edges, edges[1:])):
                raise ValueError("Bin edges must be finite, nonnegative, increasing")
            return sum(value > edge for edge in edges)

        # Keep the exact server count and timers, and bin queue and demand counts
        return (self.active_servers, tuple(sorted(self.pending)),
                bucket(self.queue, queue_edges),
                bucket(self.last_arrivals, demand_edges))

    def step(self, action: int):
        """Return (observation, reward, terminated, truncated, info).

        The trace ending is terminal for this finite-horizon objective.
        No requests are dropped; unfinished requests remain in final_queue.
        Queue cost is an end-of-step congestion proxy, not measured latency.
        """
        
        if self.t >= len(self.workload):
            raise RuntimeError("Episode finished; call reset() before step()")
        
        if isinstance(action, bool) or not isinstance(action, Integral) or action not in (0, 1, 2):
            raise ValueError("action must be 0 (remove), 1 (keep), or 2 (add)")
        
        c = self.config
        
        # Activate all servers that finished starting before this step
        self.active_servers += sum(timer == 0 for timer in self.pending)

        # Keep only the servers that still need time to start
        self.pending = [timer for timer in self.pending if timer > 0]

        changed = False
        
        # Allow an add only if active and pending servers together are below the limit
        if action == self.ADD and self.active_servers + len(self.pending) < c.max_servers:
            if c.startup_delay == 0:
                self.active_servers += 1
            else:
                self.pending.append(c.startup_delay)
            changed = True
        
        # Allow removal only when the active count is above the minimum
        elif action == self.REMOVE and self.active_servers > c.min_servers:
            self.active_servers -= 1
            changed = True

        arrivals = int(self.workload[self.t])
        queue_before = self.queue
        
        # Calculate service capacity using only servers that can process requests now
        capacity = self.active_servers * c.capacity_per_server
        completed = min(self.queue + arrivals, capacity)
        
        # Carry the unfinished requests forward to the next step
        self.queue += arrivals - completed
        
        # Calculate costs and reward
        server_cost = c.server_cost * (self.active_servers + len(self.pending))
        queue_cost = c.queue_cost * self.queue
        scaling_cost = c.scaling_cost * changed
        reward = -(server_cost + queue_cost + scaling_cost)

        # Accumulate counts and costs
        self.total_arrivals += arrivals
        self.total_completed += completed
        self.total_server_cost += server_cost
        self.total_queue_cost += queue_cost
        self.total_scaling_cost += scaling_cost
        self.total_reward += reward
        
        # Count applied actions and remember arrivals for the next decision
        self.scaling_events += int(changed)
        self.last_arrivals = arrivals
        
        # Record the action and its outcome for analysis and the interface
        info = {
            "step": self.t, "action": int(action),
            "action_applied": changed or action == self.KEEP,
            "arrivals": arrivals, "queue_before": queue_before,
            "active_servers": self.active_servers,
            "pending_servers": len(self.pending), "capacity": capacity,
            "completed": completed, "queue": self.queue,
            "server_cost": server_cost, "queue_cost": queue_cost,
            "scaling_cost": scaling_cost, "reward": reward,
        }
        self.history.append(info.copy())
        self.pending = [timer - 1 for timer in self.pending]
        
        # Advance to the next workload entry
        self.t += 1
        
        return self._observation(), reward, self.t == len(self.workload), False, info

    def summary(self):
        """Metrics for the elapsed part of this episode."""
        return {
            "steps": self.t,
            "total_arrivals": self.total_arrivals,
            "total_completed": self.total_completed,
            "final_queue": self.queue,
            "average_queue": sum(row["queue"] for row in self.history) / max(1, self.t),
            "max_queue": max((row["queue"] for row in self.history), default=0),
            "total_server_cost": self.total_server_cost,
            "total_queue_cost": self.total_queue_cost,
            "total_scaling_cost": self.total_scaling_cost,
            "total_cost": -self.total_reward,
            "total_reward": self.total_reward,
            "scaling_events": self.scaling_events,
        }

# Run this demonstration only when environment.py is executed directly
if __name__ == "__main__":
    # Demonstration only: fixed capacity of two servers, not a learned policy.
    workload = [8] * 20 + [35] * 20 + [12] * 20
    env = CloudAutoscalingEnv(workload, Config(initial_servers=2))
    observation, info = env.reset()
    done = False
    
    while not done:
        observation, reward, done, truncated, info = env.step(env.KEEP)
    
    print("Fixed-capacity demonstration:")
    for name, value in env.summary().items():
        print(f"  {name}: {value}")