"""
Discrete action ids shared by the game and the RL wrapper.

The ids are intentionally tiny integers: the tabular agents index Q-values
directly by them and the DQN outputs one logit per action.
"""

ACTION_NONE = 0
ACTION_LEFT = 1
ACTION_RIGHT = 2

NUM_ACTIONS = 3