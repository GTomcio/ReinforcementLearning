import torch
import torch.nn as nn
import gymnasium as gym

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENV_ID = "MountainCar-v0"
train_env = gym.make(ENV_ID)
eval_env = gym.make(ENV_ID)

class decision(nn.Module):
      def __init__(self, feature_size = 32):
            super().__init__()
            self.network = nn.Sequential(
                  nn.Linear(2, feature_size),
                  nn.ReLU(),
                  nn.Linear(feature_size, feature_size),
                  nn.ReLU(),
                  nn.Linear(feature_size, feature_size),
                  nn.ReLU(),
                  nn.Linear(feature_size, feature_size),
                  nn.ReLU(),
                  nn.Linear(feature_size, feature_size),
                  nn.ReLU(),
                  nn.Linear(feature_size, 3),
            )

      def forward(self, observation):
            return self.network(observation)

model = decision().to(device=DEVICE, dtype=torch.float32)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

gamma = 0.99
batches = 50
batch_episodes = 10
evaluation_episodes = 10


for batch in range(batches):
      episode_rewards = []
      episode_losses = []

      for i in range(batch_episodes):
            #env setup
            observation, info = train_env.reset()
            terminated = False
            truncated = False
            total_episode_reward = 0.0
            log_probs = []
            step_rewards = []

            valley_center = -0.524
            crossing_bonus_scale = 200.0
            start_position = float(observation[0])
            best_crossing_speed = 0.0
            previous_position = float(observation[0])

            while not truncated and not terminated:
                  observation_tensor = torch.tensor(
                        observation, dtype=torch.float32, device=DEVICE
                  )

                  action_distribution = torch.distributions.Categorical(
                        logits=model(observation_tensor)
                  )

                  sampled_action = action_distribution.sample()
                  log_probs.append(action_distribution.log_prob(sampled_action))
                  action = int(sampled_action.item())

                  observation, reward, terminated, truncated, info = train_env.step(action)
                  position = observation[0]
                  velocity = observation[1]

                  position = float(observation[0])

                  shaped_reward = float(reward)
                  #if crosses middle
                  if previous_position < valley_center <= position or position <= valley_center < previous_position:
                        crossing_speed = abs(float(observation[1]))
                        improvement = max(0.0, crossing_speed - best_crossing_speed)
                        shaped_reward += crossing_bonus_scale * improvement
                        best_crossing_speed = max(best_crossing_speed, crossing_speed)

                  step_rewards.append(shaped_reward)
                  total_episode_reward += shaped_reward

                  previous_position = position

            episode_returns = []
            cumulative_returns = []
            cumulative_returns = 0.0

            for step_reward in reversed(step_rewards):
                  cumulative_returns = step_reward + gamma * cumulative_returns
                  episode_returns.append(cumulative_returns)
            episode_returns.reverse()

            episode_loss = torch.stack(
                  [
                  -log_prob * episode_return
                       for log_prob, episode_return in zip(log_probs, episode_returns)
                  ]
            ).sum()
            episode_losses.append(episode_loss)
            episode_rewards.append(total_episode_reward)

      batch_loss = torch.stack(episode_losses).mean()
      batch_reward = sum(episode_rewards) / len(episode_rewards)

      terminated_episodes = 0
      evaluation_rewards = []
      for i in range(evaluation_episodes):
            observation, info = eval_env.reset()
            terminated = False
            truncated = False
            evaluation_reward = 0.0

            while not truncated:
                  observation_tensor = torch.tensor(
                        observation, dtype=torch.float32, device=DEVICE
                  )

                  with torch.no_grad():
                        action_scores = model(observation_tensor)
                        action = int(torch.argmax(action_scores).item())

                  observation, reward, terminated, truncated, info = eval_env.step(action)
                  evaluation_reward += float(reward)

                  if terminated:
                        terminated_episodes += 1
                        break

            evaluation_rewards.append(evaluation_reward)
            average_evaluation_reward = sum(evaluation_rewards) / len(evaluation_rewards)

      print(
            f"batch {batch + 1} reward {batch_reward:.4f} "
            f"eval {average_evaluation_reward:.2f}"
      )

      if terminated_episodes == evaluation_episodes:
            break

      optimizer.zero_grad()
      batch_loss.backward()
      optimizer.step()

train_env.close()
eval_env.close()
#show results
render_env = gym.make(ENV_ID, render_mode="human")
render_env.unwrapped.metadata = {
      **render_env.unwrapped.metadata,
      "render_fps": 30,
}
observation, info = render_env.reset()
terminated = False
truncated = False

while not terminated and not truncated:
      observation_tensor = torch.tensor(
            observation, dtype=torch.float32, device=DEVICE
      )

      with torch.no_grad():
            distribution = torch.distributions.Categorical(logits=model(observation_tensor))
            action = int(distribution.sample().item())

      observation, reward, terminated, truncated, info = render_env.step(action)

render_env.close()