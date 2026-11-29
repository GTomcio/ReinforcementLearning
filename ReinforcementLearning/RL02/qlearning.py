import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENV_ID = "MountainCar-v0"
train_env = gym.make(ENV_ID)
eval_env = gym.make(ENV_ID)

num_bins = 2
space = train_env.observation_space

assert isinstance(space, gym.spaces.Box)
low = space.low

assert isinstance(space, gym.spaces.Box)
high = space.high

position_edges = np.linspace(low[0], high[0], num_bins + 1)[1:-1]
velocity_edges = np.linspace(low[1], high[1], num_bins + 1)[1:-1]

def discreticize_observation(observation):
      position, velocity = observation

      position_bin = np.searchsorted(position_edges, position, side="right")
      velocity_bin = np.searchsorted(velocity_edges, position, side="right")

      return position_bin, velocity_bin