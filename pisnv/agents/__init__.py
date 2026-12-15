"""RL agents for Doodle Jump."""

from .tabular_q import TabularQAgent
from .dqn import DQNAgent

__all__ = ["TabularQAgent", "DQNAgent"]
