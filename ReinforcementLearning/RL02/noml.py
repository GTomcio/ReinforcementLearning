import torch
import torch.nn as nn
import gymnasium as gym

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENV_ID = "MountainCar-v0"
train_env = gym.make(ENV_ID)
eval_env = gym.make(ENV_ID)

runs = 10

def decision(position, velocity) -> int:
      if velocity >= 0:
            return 2
      else:
            return 0

for run in range(runs):
      observation, info = train_env.reset()
      terminated = False
      truncated = False
      episode_reward = 0

      while not terminated and not truncated:
            position = observation[0]
            velocity = observation[1]

            action = decision(position, velocity)
            observation, reward, terminated, truncated, info = train_env.step(action)

            episode_reward += float(reward)

      print(f"run {run} reward {episode_reward}")

render_env = gym.make(ENV_ID, render_mode="human")
render_env.unwrapped.metadata = {
      **render_env.unwrapped.metadata,
      "render_fps": 30,
}
observation, info = render_env.reset()
terminated = False
truncated = False

while not terminated and not truncated:
      position = observation[0]
      velocity = observation[1]
      
      action = decision(position, velocity)

      observation, reward, terminated, truncated, info = render_env.step(action)

render_env.close()