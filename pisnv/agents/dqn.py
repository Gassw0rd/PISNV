"""
Deep Q-Network agent (Mnih et al., 2015) with the standard stabilisers:

  * experience replay buffer (uniform sampling),
  * target network (periodically synced with the online network),
  * Double DQN target (van Hasselt et al., 2016):
        a* = argmax_a Q_online(s', a)
        y  = r + gamma * Q_target(s', a*) * (1 - done)
  * epsilon-greedy exploration with linear decay.

The observation is a stack of `frame_stack` RGB frames (H, W, 3) uint8;
frames are converted to grayscale and scaled to [0, 1] before the network.
"""

import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, in_channels=4, n_actions=3, pooled_size=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        # Adaptive pooling keeps the head size independent of the input
        # resolution (84x84 and 64x64 frames are both supported).
        self.pool = nn.AdaptiveAvgPool2d((pooled_size, pooled_size))
        self.head = nn.Sequential(
            nn.Linear(32 * pooled_size * pooled_size, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x):
        features = self.pool(self.conv(x))
        features = features.flatten(1)
        return self.head(features)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size, rng):
        batch = rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.stack(states),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.stack(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


def _to_gray(frame_stack):
    """(stack, H, W, 3) uint8 -> (stack, H, W) uint8."""
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gray = frame_stack.astype(np.float32) @ weights
    return np.clip(gray, 0, 255).astype(np.uint8)


class DQNAgent:
    def __init__(
        self,
        n_actions=3,
        frame_stack=4,
        lr=1e-4,
        gamma=0.99,
        batch_size=32,
        buffer_size=10000,
        min_buffer=1000,
        train_every=4,
        target_update=1000,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=50000,
        seed=0,
        device="cpu",
    ):
        self.n_actions = int(n_actions)
        self.frame_stack = int(frame_stack)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.min_buffer = int(min_buffer)
        self.train_every = int(train_every)
        self.target_update = int(target_update)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay_steps = int(epsilon_decay_steps)
        self.device = torch.device(device)

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = random.Random(seed)

        self.q = QNetwork(self.frame_stack, self.n_actions).to(self.device)
        self.target = QNetwork(self.frame_stack, self.n_actions).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.env_steps = 0
        self.train_steps = 0

    @property
    def epsilon(self):
        frac = min(1.0, self.env_steps / max(1, self.epsilon_decay_steps))
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def _preprocess(self, obs):
        return _to_gray(obs)

    def act(self, obs, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        gray = self._preprocess(obs)
        # Network expects (batch, channels=frame_stack, H, W).
        x = torch.as_tensor(gray, dtype=torch.float32, device=self.device)
        x = x.div_(255.0).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q(x)
        return int(q_values.argmax(dim=1).item())

    def observe(self, state, action, reward, next_state, done):
        gray_state = self._preprocess(state)
        gray_next = self._preprocess(next_state)
        self.buffer.push(gray_state, action, reward, gray_next, done)
        self.env_steps += 1

        if self.env_steps % self.train_every == 0 and len(self.buffer) >= self.min_buffer:
            self.train_step()
        if self.env_steps % self.target_update == 0:
            self.target.load_state_dict(self.q.state_dict())

    def train_step(self):
        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size, self.rng
        )

        states = torch.as_tensor(states, dtype=torch.float32, device=self.device).div_(255.0)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device).div_(255.0)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        q_values = self.q(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.q(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + self.gamma * next_q * (1.0 - dones)

        loss = F.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()
        self.train_steps += 1
        return float(loss.item())

    def on_episode_end(self):
        pass

    @property
    def table_size(self):
        return None

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "q": self.q.state_dict(),
                "target": self.target.state_dict(),
                "env_steps": self.env_steps,
                "train_steps": self.train_steps,
                "config": {
                    "n_actions": self.n_actions,
                    "frame_stack": self.frame_stack,
                    "gamma": self.gamma,
                    "batch_size": self.batch_size,
                    "buffer_size": len(self.buffer.buffer) if self.buffer.buffer else 0,
                    "lr": self.optimizer.param_groups[0]["lr"],
                },
            },
            path,
        )

    @classmethod
    def load(cls, path, seed=0):
        data = torch.load(path, map_location="cpu", weights_only=False)
        cfg = data["config"]
        agent = cls(
            n_actions=cfg["n_actions"],
            frame_stack=cfg["frame_stack"],
            lr=cfg.get("lr", 1e-4),
            gamma=cfg["gamma"],
            batch_size=cfg["batch_size"],
            seed=seed,
        )
        agent.q.load_state_dict(data["q"])
        agent.target.load_state_dict(data["target"])
        agent.env_steps = data.get("env_steps", 0)
        agent.train_steps = data.get("train_steps", 0)
        return agent
