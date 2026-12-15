"""
Tabular Q-learning.

The same class is used for both tabular agents:
  * agent #1 - state is a tuple produced by InternalStateEncoder;
  * agent #2 - state is a hashable object (bytes) produced by the image
    encoder, so the Q-table is simply a dict keyed by that object.

Update rule:
    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') * (1 - done) - Q(s, a))

Exploration: epsilon-greedy with linear-in-log-space decay per environment
step (epsilon = max(eps_end, eps_start * decay ** steps)).
"""

import pickle

import numpy as np


class TabularQAgent:
    def __init__(
        self,
        n_actions=3,
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.99997,
        seed=0,
    ):
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)

        self.q = {}
        self.steps = 0
        self.rng = np.random.default_rng(seed)

    @property
    def epsilon(self):
        return max(self.epsilon_end, self.epsilon_start * (self.epsilon_decay ** self.steps))

    def _q(self, state):
        values = self.q.get(state)
        if values is None:
            values = np.zeros(self.n_actions, dtype=np.float64)
            self.q[state] = values
        return values

    def act(self, state, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        values = self._q(state)
        best = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best))

    def update(self, state, action, reward, next_state, done):
        values = self._q(state)
        target = float(reward)
        if not done:
            next_values = self.q.get(next_state)
            if next_values is not None:
                target += self.gamma * float(next_values.max())
        values[action] += self.alpha * (target - values[action])
        self.steps += 1

    # Unified interface with DQNAgent
    def observe(self, state, action, reward, next_state, done):
        self.update(state, action, reward, next_state, done)

    def on_episode_end(self):
        pass

    @property
    def table_size(self):
        return len(self.q)

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump({"q": self.q, "steps": self.steps, "config": {
                "n_actions": self.n_actions,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon_start": self.epsilon_start,
                "epsilon_end": self.epsilon_end,
                "epsilon_decay": self.epsilon_decay,
            }}, fh)

    @classmethod
    def load(cls, path, seed=0):
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        cfg = data["config"]
        agent = cls(
            n_actions=cfg["n_actions"],
            alpha=cfg["alpha"],
            gamma=cfg["gamma"],
            epsilon_start=cfg["epsilon_start"],
            epsilon_end=cfg["epsilon_end"],
            epsilon_decay=cfg["epsilon_decay"],
            seed=seed,
        )
        agent.q = data["q"]
        agent.steps = data["steps"]
        return agent
