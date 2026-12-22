""" 
Implements DQN and Double DQN agents for cloud server autoscaling

The agent is an independently written implementation of the standard DQN
and Double DQN algorithms, using PyTorch.

The encoder preserves exactly the information in environment.tabular_state().
It does not give deep agents access to future arrivals or extra observations.
Run 'python deep_rl_agents.py --quick' for an integration check.
"""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from environment import CloudAutoscalingEnv, Config
from workloads import generate_workload


class StateEncoder:
    """Convert (active, pending_timers, queue_bin, demand_bin) to a fixed vector."""

    def __init__(self, config, timer_slots=4):
        # Use the simulator limit to size the active-server part of the vector
        self.max_servers = config.max_servers
        # Timer zero is a real state: the pending server activates next step.
        self.timer_slots = max(timer_slots, config.startup_delay, 1)
        self.state_dim = self.max_servers + 1 + self.timer_slots + 5 + 5

    def encode(self, state):
        # Read the same discrete observations used by the tabular agents
        active, timers, queue_bin, demand_bin = state
        if not 0 <= active <= self.max_servers:
            raise ValueError(f"Unexpected active-server count: {active}")
        if not (0 <= queue_bin < 5 and 0 <= demand_bin < 5):
            raise ValueError("Expected the default five queue/demand bins.")

        # Start with zeros, then set the entry for the observed active-server count
        vector = np.zeros(self.state_dim, dtype=np.float32)
        vector[active] = 1.0
        offset = self.max_servers + 1

        # A histogram is a lossless representation of the sorted pending timers
        # It distinguishes no pending server from a pending server with timer=0
        for timer in timers:
            if not 0 <= timer < self.timer_slots:
                raise ValueError(f"Timer {timer} exceeds the encoder range.")
            vector[offset + timer] += 1.0 / self.max_servers

        # Move past the timer histogram to encode queue and demand separately
        offset += self.timer_slots

        vector[offset + queue_bin] = 1.0
        vector[offset + 5 + demand_bin] = 1.0
        return vector


class QNetwork(nn.Module):
    """Two hidden layers, with one output per discrete scaling decision."""

    def __init__(self, state_dim, hidden_size=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 3),
        )

    def forward(self, states):
        return self.layers(states)


class ReplayBuffer:
    """Preallocated ring buffer for experience replay."""

    def __init__(self, capacity, state_dim, seed):
        self.states = np.empty((capacity, state_dim), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.done = np.empty(capacity, dtype=np.float32)
        self.capacity = capacity
        
        # Track where the next write goes and how many entries are ready to sample
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def add(self, state, action, reward, next_state, done):
        # Write each transition into the next available slot
        i = self.position
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.done[i] = float(done)
        
        # Wrap around when full so new transitions replace the oldest ones
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        # Sample distinct populated slots for this minibatch
        indices = self.rng.choice(self.size, batch_size, replace=False)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.done[indices],
        )


@dataclass(frozen=True)
class DeepConfig:
    # Starting values; tune them on validation data before final experiments
    hidden_size: int = 64
    learning_rate: float = 0.001
    gamma: float = 0.90
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.99
    replay_capacity: int = 50000
    batch_size: int = 64
    learning_starts: int = 500
    train_every: int = 4
    target_sync_updates: int = 200
    gradient_clip: float = 10.0

    def __post_init__(self):
        # Validate discount and exploration settings before training starts
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0,1]")
        if not 0 <= self.epsilon_min <= self.epsilon_start <= 1:
            raise ValueError("Invalid epsilon settings")
        if not 0 < self.epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0,1]")
        if not 0 < self.batch_size <= self.replay_capacity:
            raise ValueError("Invalid replay/batch sizes")
        if not 0 <= self.learning_starts <= self.replay_capacity:
            raise ValueError("Invalid replay warmup")
        if min(self.hidden_size, self.train_every, self.target_sync_updates) <= 0:
            raise ValueError("Network dimensions and update intervals must be positive")
        if min(self.learning_rate, self.gradient_clip) <= 0:
            raise ValueError("Optimizer values must be positive")


class DQNAgent:
    """Off-policy deep Q-learning; target network is updated periodically."""

    # Use the standard DQN target in the base class
    double = False

    def __init__(self, config, params=None, seed=42, device="cpu"):
        self.environment_config = config
        self.params = params or DeepConfig()
        hp = self.params
        
        # Build the observation encoder and select the device for model computation
        self.encoder = StateEncoder(config)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        # Initialize weights reproducibly
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.online = QNetwork(self.encoder.state_dim, hp.hidden_size).to(self.device)
            self.target = QNetwork(self.encoder.state_dim, hp.hidden_size).to(self.device)

        # Copy the online weights to the target network
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.target.eval()
        
        # Use Adam to update the online network from replay samples
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=hp.learning_rate)
        self.replay = ReplayBuffer(hp.replay_capacity, self.encoder.state_dim, seed + 1)
        
        # Initialize exploration, training counters, and loss history
        self.epsilon = hp.epsilon_start
        self.environment_steps = 0
        self.gradient_updates = 0
        self.losses = []

    def choose_action(self, state, training=True):
        # Occasionally choose a random action during training
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(3))
        
        # Encode the state and add a batch dimension for the network
        features = torch.as_tensor(
            self.encoder.encode(state), device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            # Choose the highest predicted Q-value without recording gradients
            return int(self.online(features).argmax(dim=1).item())

    def observe(self, state, action, reward, next_state, done):
        # Store the encoded state transition before deciding whether to train
        self.replay.add(
            self.encoder.encode(state), action, reward,
            self.encoder.encode(next_state), done,
        )
        self.environment_steps += 1
        hp = self.params

        if len(self.replay) < max(hp.batch_size, hp.learning_starts):
            return None
        
        # Update only at the configured environment-step interval
        if self.environment_steps % hp.train_every != 0:
            return None

        states, actions, rewards, next_states, dones = (
            torch.as_tensor(x, device=self.device)
            for x in self.replay.sample(hp.batch_size)
        )

        # Extract the current Q-value only for the action actually taken
        prediction = self.online(states).gather(1, actions[:, None]).squeeze(1)

        with torch.no_grad():
            if self.double:
                # Select with the online network, evaluate with the target network
                best_actions = self.online(next_states).argmax(dim=1, keepdim=True)
                future = self.target(next_states).gather(1, best_actions).squeeze(1)
            else:
                future = self.target(next_states).amax(dim=1)
            
            # Add discounted future value only for transitions that end in a nonterminal state
            target = rewards + hp.gamma * (1.0 - dones) * future

        # Huber loss is less sensitive to large TD errors during queue buildup.
        loss = F.smooth_l1_loss(prediction, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), hp.gradient_clip)
        self.optimizer.step()
        self.gradient_updates += 1

        # Refresh the target network after the configured number of optimizer updates
        if self.gradient_updates % hp.target_sync_updates == 0:
            self.target.load_state_dict(self.online.state_dict())

        # Record the scalar loss and flag non-finite values
        value = float(loss.item())
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite DQN loss")
        self.losses.append(value)
        return value

    def decay_epsilon(self):
        # Reduce exploration after each episode while respecting the minimum
        self.epsilon = max(self.params.epsilon_min, self.epsilon * self.params.epsilon_decay)

    def save(self, path):
        """Store an evaluation checkpoint"""
        torch.save({
            "algorithm": type(self).__name__,
            "environment_config": asdict(self.environment_config),
            "params": asdict(self.params),
            "online_weights": self.online.state_dict(),
            "epsilon": self.epsilon,
        }, Path(path))

    @classmethod
    def load(cls, path, device="cpu"):
        """Restore a model for greedy evaluation"""
        checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
        if checkpoint["algorithm"] != cls.__name__:
            raise ValueError("Checkpoint algorithm does not match the agent class.")

        # Create an agent with the saved settings before restoring its network weights
        agent = cls(
            Config(**checkpoint["environment_config"]),
            DeepConfig(**checkpoint["params"]),
            device=device,
        )

        # Load the same saved weights into both networks
        agent.online.load_state_dict(checkpoint["online_weights"])
        agent.target.load_state_dict(checkpoint["online_weights"])
        agent.epsilon = checkpoint["epsilon"]
        return agent


class DoubleDQNAgent(DQNAgent):
    """Uses the Double DQN target to reduce maximization bias"""

    # Reuse the DQN implementation with Double DQN target calculation enabled
    double = True


def train_dqn(num_episodes=1000, steps=200, kind="periodic", config=None,
              agent=None, seed_start=0, verbose=True):
    """Train on a new reproducible trace each episode, like the tabular agents."""
    if config is None:
        config = Config(initial_servers=3, startup_delay=1)
    if agent is None:
        agent = DQNAgent(config)
    
    # Keep simulator settings consistent with the agent and encoder
    if config != agent.environment_config:
        raise ValueError("Training config must match the agent's encoder/config.")
    rewards = []

    # Use a new seeded workload trace for every training episode
    for episode in range(num_episodes):
        env = CloudAutoscalingEnv(
            generate_workload(kind, steps=steps, seed=seed_start + episode), config
        )
        state = env.tabular_state()
        done = False
        while not done:
            # Choose an action, advance the simulator, and observe the resulting transition
            action = agent.choose_action(state, training=True)
            _, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = env.tabular_state()

            # Add the transition to replay and update the network if training is due
            agent.observe(state, action, reward, next_state, done)
            state = next_state

        # Save the total episode reward before decaying exploration
        rewards.append(env.summary()["total_reward"])
        agent.decay_epsilon()
        if verbose and (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}/{num_episodes} | "
                  f"Mean reward={np.mean(rewards[-100:]):.2f} | "
                  f"Epsilon={agent.epsilon:.4f}", flush=True)

    return agent, rewards


def evaluate_deep(agent, workload, config):
    """Greedy evaluation without learning, using existing experiment metrics"""
    
    # Use the same metric definitions as the other controllers
    from experiments import collect_metrics
    env = CloudAutoscalingEnv(workload, config)
    done = False
    while not done:
        # Run the learned policy greedily without replay updates or exploration
        action = agent.choose_action(env.tabular_state(), training=False)
        _, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return collect_metrics(env.summary())


def quick_check():
    """Test both real agents on all requested delay values"""
    import tempfile
    torch.set_num_threads(1)
    start = time.perf_counter()
    hp = DeepConfig(batch_size=32, learning_starts=32, target_sync_updates=10)
    
    # Test both agent types across four server startup delays
    for delay in (0, 1, 2, 4):
        cfg = Config(initial_servers=3, startup_delay=delay)
        for cls in (DQNAgent, DoubleDQNAgent):
            
            # Create an agent with the saved settings before restoring its network weights
            agent = cls(cfg, hp, seed=42)
            agent, rewards = train_dqn(
                num_episodes=5, steps=200, kind="periodic", config=cfg,
                agent=agent, seed_start=40000, verbose=False,
            )
            assert len(rewards) == 5 and agent.gradient_updates > 0
            workload = generate_workload("periodic", steps=200, seed=34000)
            result = evaluate_deep(agent, workload, cfg)
            
            # Verify that saving and loading preserves evaluation results on the same trace
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.pt"
                agent.save(path)
                restored = cls.load(path)
                restored_result = evaluate_deep(restored, workload, cfg)
                assert result == restored_result, "Checkpoint mismatch"
            print(f"PASS | {cls.__name__:15} | delay={delay} | "
                  f"updates={agent.gradient_updates:3d} | "
                  f"cost={result['total_cost']:.2f}", flush=True)
    print(f"Quick check completed in {time.perf_counter() - start:.1f} seconds.")
    print("This is a functionality check, NOT a performance comparison.")


if __name__ == "__main__":
    # Run the integration check only when the quick flag is supplied
    parser = argparse.ArgumentParser(description="Deep RL agent integration check")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        quick_check()
    else:
        parser.print_help()
