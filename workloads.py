"""Reproducible synthetic request arrivals for environment.py.

All functions return list[int]: requests arriving DURING each simulation
step, not requests per second. Only Python's standard library is used.
Arrivals are Poisson samples: their expected count and variance equal the
specified rate. These are illustrative workloads, not real cloud traces.
"""

import math
import random
from numbers import Integral, Real


def _integer(name, value, minimum=1):
    # Reject booleans even though Python treats them as integers
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(name, value, minimum=0):
    # Require a real, finite value at or above the stated minimum
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < minimum):
        raise ValueError(f"{name} must be finite and >= {minimum}")


def _rng(steps, seed):
    _integer("steps", steps)
    # Validate explicit seeds. None lets Python choose the initial random state
    if seed is not None:
        _integer("seed", seed, minimum=0)
    # A local generator avoids changing randomness elsewhere in the project.
    return random.Random(seed)


def _poisson(rate, rng):
    """Exact Poisson sampling via independent chunks of rate <= 30.

    Chunking prevents exp(-rate) underflow for larger rates. This simple
    sampler suits our small simulator; runtime grows with arrival rate.
    """
    # Accumulate the samples for all chunks. A rate of zero returns zero arrivals
    total = 0
    
    # Track how much of the requested rate is still unsampled
    remaining = rate
    while remaining > 0:
        chunk = min(remaining, 30.0)
        threshold = math.exp(-chunk)
        
        # Start with an empty product and count the uniform draws
        product = 1.0
        count = 0
        
        # Multiply by successive uniform draws until the product crosses the threshold
        while product > threshold:
            product *= rng.random()
            count += 1
        total += max(0, count - 1)
        remaining -= chunk
    
    # Independent Poisson counts add to a Poisson count with the combined rate
    return total


def steady_workload(steps=200, rate=20.0, seed=0):
    """Independent arrivals around a constant expected count per step."""
    rng = _rng(steps, seed)
    _number("rate", rate)
    
    # Sample one count per step at the same expected rate
    return [_poisson(rate, rng) for _ in range(steps)]


def periodic_workload(steps=200, base_rate=25.0, amplitude=15.0,
                      period=50, phase=None, seed=0):
    """Poisson arrivals with a sinusoidal expected rate.

    Expected rate = base_rate + amplitude * sin(2*pi*t/period + phase).
    amplitude <= base_rate prevents negative rates. phase is radians;
    None randomizes the starting phase using the local seed so episodes
    need not all start at the same point in the cycle.
    """
    rng = _rng(steps, seed)
    _number("base_rate", base_rate)
    _number("amplitude", amplitude)
    _integer("period", period, minimum=2)
    if amplitude > base_rate:
        raise ValueError("amplitude must be <= base_rate")
    if phase is None:
        phase = rng.uniform(0, 2 * math.pi)
    elif (isinstance(phase, bool) or not isinstance(phase, Real)
          or not math.isfinite(phase)):
        raise ValueError("phase must be finite or None")
    
    # Compute the expected count at each step, then sample arrivals. Clamp any round-off below zero
    return [
        _poisson(max(0.0, base_rate + amplitude * math.sin(
            2 * math.pi * t / period + phase)), rng)
        for t in range(steps)
    ]


def bursty_workload(steps=200, base_rate=12.0, burst_rate=42.0,
                    burst_probability=0.05, burst_duration=8, seed=0):
    """Occasional non-overlapping high-demand intervals.

    At each normal step, a burst starts with burst_probability and lasts
    burst_duration steps including that step. burst_rate is the TOTAL
    expected count during a burst, not an increment. A final burst may
    be cut short by the episode ending. Probability is per eligible step,
    not the proportion of all steps spent in bursts.
    """
    rng = _rng(steps, seed)
    _number("base_rate", base_rate)
    _number("burst_rate", burst_rate)
    _number("burst_probability", burst_probability)
    _integer("burst_duration", burst_duration)
    if burst_probability > 1:
        raise ValueError("burst_probability must be <= 1")
    if burst_rate < base_rate:
        raise ValueError("burst_rate must be >= base_rate")

    # Separate streams keep burst timing independent of Poisson sampling
    timing_rng = random.Random(rng.getrandbits(64))
    remaining = 0
    
    # Collect one integer arrival count for each simulation step
    arrivals = []
    for _ in range(steps):
        # Try to start a burst only when no burst is already active
        if remaining == 0 and timing_rng.random() < burst_probability:
            remaining = burst_duration
        rate = burst_rate if remaining > 0 else base_rate
        
        # Sample this step’s arrivals from the chosen rate
        arrivals.append(_poisson(rate, rng))
        remaining = max(0, remaining - 1)
    
    # Return only the requested number of steps, even if a final burst is cut short
    return arrivals


def generate_workload(kind="steady", steps=200, seed=0, **kwargs):
    """Shared entry point for training scripts and the future dashboard.

    Example: generate_workload('periodic', steps=300, seed=42, period=60)
    Extra keyword arguments are forwarded to the chosen generator.
    """
    generators = {
        "steady": steady_workload,
        "periodic": periodic_workload,
        "bursty": bursty_workload,
    }
    if not isinstance(kind, str) or kind not in generators:
        raise ValueError("kind must be 'steady', 'periodic', or 'bursty'")
    
    # Forward common settings and any parameters specific to the chosen pattern
    return generators[kind](steps=steps, seed=seed, **kwargs)


# Run a small simulator demonstration when this file is executed directly
if __name__ == "__main__":
    from environment import CloudAutoscalingEnv, Config

    for kind in ("steady", "periodic", "bursty"):
        workload = generate_workload(kind, steps=200, seed=42)
        
        # Start each demonstration with three servers
        env = CloudAutoscalingEnv(workload, Config(initial_servers=3))
        for _ in workload:
            env.step(env.KEEP)
        metrics = env.summary()
        print(f"{kind}: mean arrivals={sum(workload)/len(workload):.2f}, "
              f"peak arrivals={max(workload)}, "
              f"mean queue={metrics['average_queue']:.2f}, "
              f"final queue={metrics['final_queue']}")