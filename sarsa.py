"""
Implements a SARSA agent for cloud server autoscaling,
including on-policy learning, training, model persistence,
and performance evaluation.
"""

import numpy as np

from environment import CloudAutoscalingEnv, Config
from workloads import generate_workload
from q_learning import QLearningAgent, evaluate_agent


class SARSAAgent(QLearningAgent):
    """On-policy SARSA agent with epsilon-greedy action selection."""

    def update(self, state, action, reward, next_state, next_action, done):
        """Update Q(s,a) using the actual next action selected by the policy."""

        values = self.get_q_values(state)
        target = reward

        # Bootstrap only when the episode has not terminated.
        if not done:
            target += self.gamma * self.get_q_values(next_state)[next_action]

        # Apply the SARSA temporal-difference update.
        values[action] += self.alpha * (target - values[action])


def train_sarsa(num_episodes=1000, steps=200, kind="periodic",
                config=None, agent=None, seed_start=0):
    """Train SARSA on reproducible, independently generated workloads."""

    if config is None:
        config = Config(initial_servers=3, startup_delay=1)
    if agent is None:
        agent = SARSAAgent()

    episode_rewards = []

    for episode in range(num_episodes):
        # Use the same workload seeds as Q-Learning for comparison.
        workload = generate_workload(
            kind, steps=steps, seed=seed_start + episode
        )
        env = CloudAutoscalingEnv(workload, config)
        env.reset()

        state = env.tabular_state()

        # SARSA selects the initial action before entering the loop.
        action = agent.choose_action(state)
        done = False

        while not done:
            # Execute the previously selected action.
            _, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = env.tabular_state()

            # Select the actual next action before updating Q-values.
            next_action = (
                None if done else agent.choose_action(next_state)
            )

            agent.update(
                state, action, reward, next_state, next_action, done
            )

            # Carry the selected action forward to the next interaction.
            state, action = next_state, next_action

        episode_rewards.append(env.summary()["total_reward"])
        agent.decay_epsilon()

        # Report the mean reward and exploration rate every 100 episodes.
        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}/{num_episodes} | "
                  f"Avg Reward: {np.mean(episode_rewards[-100:]):.2f} | "
                  f"Epsilon: {agent.epsilon:.4f}")

    return agent, episode_rewards


if __name__ == "__main__":
    # Train and save the independent SARSA model.
    agent, rewards = train_sarsa()
    agent.save("sarsa_model.json")

    print("\n===== SARSA Training Completed =====")
    print(f"Learned states: {len(agent.q_table)}")
    print(f"First 100 mean reward: {np.mean(rewards[:100]):.2f}")
    print(f"Last 100 mean reward: {np.mean(rewards[-100:]):.2f}")

    # Reuse the same evaluation function and unseen workloads.
    print("\n===== Evaluation: Unseen Periodic Workloads =====")
    metrics = evaluate_agent(SARSAAgent.load("sarsa_model.json"))

    for name, value in metrics.items():
        print(f"{name}: {value:.2f}")
