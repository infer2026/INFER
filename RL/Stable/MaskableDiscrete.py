from typing import Any

import numpy as np
from stable_baselines3.common.env_checker import spaces

from RL import Env


class MaskableDiscrete(spaces.Discrete):
    def __init__(self, env: Env, n: int):
        self.env = env
        super().__init__(n)

    def sample(self, mask=None):
        if mask is not None:
            raise NotImplementedError()
        available_actions = self.env.get_available_actions_vector()
        indices = np.where(available_actions == 1)[0]
        random_action = np.random.choice(indices)
        return random_action

