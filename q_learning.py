
"""
Implements a Q-Learning agent for cloud server autoscaling,
including action selection, Q-value updates, training,
model saving and loading, and performance evaluation.
"""
import json
import random
from pathlib import Path

import numpy as np

from environment import CloudAutoscalingEnv, Config
from workloads import generate_workload


class QLearningAgent:
    """
    Tabular Q-Learning agent with epsilon-greedy exploration.
    """

    def __init__(self, alpha=0.1, gamma=0.95, epsilon=1.0,
                 epsilon_min=0.05, epsilon_decay=0.995, seed=42):

        # Learning rate: controls the size of each Q-value update.
        self.alpha = alpha

        # Discount factor: determines the importance of future rewards.
        self.gamma = gamma

        # Exploration probability and its decay parameters.
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Available actions: Remove, Keep, Add.
        self.actions = (0, 1, 2)

        # Store Q-values in a dictionary for encountered states.
        self.q_table = {}

        # Local random generator for reproducible experiments.
        self.rng = random.Random(seed)

    def get_q_values(self, state):
        """
        Return the Q-values of all actions for a given state.
        Initialize unseen states with zero Q-values.
        """

        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))

        return self.q_table[state]

    def choose_action(self, state, training=True):
        """
        Select an action using the epsilon-greedy policy.
        During evaluation, disable epsilon-based exploration.
        """

        # Exploration: select a random action with probability epsilon.
        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)

        # Retrieve Q-values for the current state.
        if training:
            values = self.get_q_values(state)
        else:
            # Evaluation must not modify the learned Q-table.
            values = self.q_table.get(
                state, np.zeros(len(self.actions))
            )

        # Exploitation: select an action with the highest Q-value.
        best = np.flatnonzero(values == np.max(values))

        # Random tie-breaking between equally valued actions.
        return int(self.rng.choice(best.tolist()))

    def update(self, state, action, reward, next_state, done):
        """
        Update the Q-value using the Q-Learning update rule.

        Q(s,a) = Q(s,a) + alpha *
                 [r + gamma * max Q(s',a') - Q(s,a)]
        """

        # Retrieve the Q-values of the current state.
        values = self.get_q_values(state)

        # The immediate reward is the initial TD target.
        target = reward

        # Include future rewards only for non-terminal states.
        if not done:
            target += self.gamma * np.max(
                self.get_q_values(next_state)
            )

        # Compute the TD error and update the selected Q-value.
        values[action] += self.alpha * (
            target - values[action]
        )

    def decay_epsilon(self):
        """
        Gradually reduce exploration while maintaining
        a minimum exploration probability.
        """

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def get_policy(self):
        """
        Extract a deterministic greedy policy
        from the learned Q-table.
        """

        # Select the highest-valued action for each learned state.
        return {
            state: int(np.argmax(values))
            for state, values in self.q_table.items()
        }

    def save(self, filepath):
        """
        Save the learned Q-table and hyperparameters
        to a JSON file.
        """

        data = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,

            # Convert NumPy arrays to JSON-compatible lists.
            "q_table": [
                [state, values.tolist()]
                for state, values in self.q_table.items()
            ]
        }

        # Write the trained model to disk.
        Path(filepath).write_text(
            json.dumps(data),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, filepath, seed=42):
        """
        Restore a previously trained Q-Learning agent
        from a JSON file.
        """

        # Read the saved model.
        data = json.loads(
            Path(filepath).read_text(encoding="utf-8")
        )

        # Restore the original hyperparameters.
        agent = cls(
            alpha=data["alpha"],
            gamma=data["gamma"],
            epsilon=data["epsilon"],
            epsilon_min=data["epsilon_min"],
            epsilon_decay=data["epsilon_decay"],
            seed=seed
        )

        # Reconstruct the Q-table and its tuple-based state keys.
        for state, values in data["q_table"]:

            active, pending, queue_bin, demand_bin = state

            key = (
                active,
                tuple(pending),
                queue_bin,
                demand_bin
            )

            agent.q_table[key] = np.array(
                values, dtype=float
            )

        return agent


def train_q_learning(num_episodes=1000, steps=200,
                     kind="periodic", config=None,
                     agent=None, seed_start=0):
    """
    Train a Q-Learning agent using simulated cloud workloads.

    A different workload is generated for each episode
    to expose the agent to different traffic patterns.
    """

    # Initialize the default environment configuration.
    if config is None:
        config = Config(
            initial_servers=3,
            startup_delay=1
        )

    # Create an agent if no existing agent is provided.
    if agent is None:
        agent = QLearningAgent()

    # Store cumulative rewards for learning curve analysis.
    episode_rewards = []

    # Main training loop.
    for episode in range(num_episodes):

        # Generate a reproducible workload for this episode.
        workload = generate_workload(
            kind,
            steps=steps,
            seed=seed_start + episode
        )

        # Initialize a new simulation environment.
        env = CloudAutoscalingEnv(workload, config)

        env.reset()

        # Convert the observation into a discrete tabular state.
        state = env.tabular_state()

        done = False

        # Agent-environment interaction loop.
        while not done:

            # Select an action using epsilon-greedy exploration.
            action = agent.choose_action(state)

            # Execute the action and receive feedback.
            _, reward, terminated, truncated, _ = env.step(
                action
            )

            # Check whether the episode has ended.
            done = terminated or truncated

            # Obtain the next discrete state.
            next_state = env.tabular_state()

            # Update the Q-table using the observed experience.
            agent.update(
                state,
                action,
                reward,
                next_state,
                done
            )

            # Move to the next state.
            state = next_state

        # Record the cumulative reward of the completed episode.
        episode_rewards.append(
            env.summary()["total_reward"]
        )

        # Reduce exploration after each episode.
        agent.decay_epsilon()

        # Report average training performance every 100 episodes.
        if (episode + 1) % 100 == 0:

            print(
                f"Episode {episode + 1}/{num_episodes} | "
                f"Avg Reward: "
                f"{np.mean(episode_rewards[-100:]):.2f} | "
                f"Epsilon: {agent.epsilon:.4f}"
            )

    return agent, episode_rewards


def evaluate_agent(agent, num_episodes=10, steps=200,
                   kind="periodic", config=None,
                   seed_start=10000):
    """
    Evaluate a trained agent on unseen workloads.

    Evaluation uses greedy action selection without
    updating the learned Q-table.
    """

    # Use the same environment configuration as training.
    if config is None:
        config = Config(
            initial_servers=3,
            startup_delay=1
        )

    # Store performance metrics for all evaluation episodes.
    results = []

    for episode in range(num_episodes):

        # Generate a test workload using independent seeds.
        workload = generate_workload(
            kind,
            steps=steps,
            seed=seed_start + episode
        )

        # Initialize the evaluation environment.
        env = CloudAutoscalingEnv(workload, config)

        env.reset()

        done = False

        while not done:

            # Select a greedy action without epsilon exploration.
            action = agent.choose_action(
                env.tabular_state(),
                training=False
            )

            # Execute the action without updating the Q-table.
            _, _, terminated, truncated, _ = env.step(action)

            done = terminated or truncated

        # Collect the final metrics of the episode.
        results.append(env.summary())

    # Calculate average performance across evaluation episodes.
    metrics = {
        key: float(np.mean([row[key] for row in results]))
        for key in (
            "total_reward",
            "total_cost",
            "average_queue",
            "final_queue",
            "scaling_events"
        )
    }

    # Measure the variability of cumulative rewards.
    metrics["std_reward"] = float(
        np.std([r["total_reward"] for r in results])
    )

    return metrics


if __name__ == "__main__":

    # Train the Q-Learning agent.
    agent, rewards = train_q_learning()

    # Save the trained model for future evaluation and deployment.
    agent.save("q_learning_model.json")

    # Display a summary of the training process.
    print("\n===== Training Completed =====")

    print(f"Learned states: {len(agent.q_table)}")

    print(
        f"First 100 mean reward: "
        f"{np.mean(rewards[:100]):.2f}"
    )

    print(
        f"Last 100 mean reward: "
        f"{np.mean(rewards[-100:]):.2f}"
    )

    # Load and evaluate the trained agent on unseen workloads.
    print("\n===== Evaluation: Unseen Periodic Workloads =====")

    metrics = evaluate_agent(
        QLearningAgent.load("q_learning_model.json")
    )

    # Display the evaluation results.
    for name, value in metrics.items():
        print(f"{name}: {value:.2f}")