from collections import namedtuple
from typing import NamedTuple
# import gym
import numpy as np

ActionResult = NamedTuple(
    "ActionResult",
    [("new_state", np.ndarray), ("reward", float), ("done", bool), ("partially_done", bool)]
)

class Environment:
    def get_observation_space(self):
        raise Exception('Not implemented')

    def get_action_space(self):
        raise Exception('Not implemented')

    def step(self, action) -> ActionResult:
        raise Exception('Not implemented')

    def sample(self) -> ActionResult:
        raise Exception('Not implemented')

    def reset(self):
        raise Exception('Not implemented')

    # return the type of its own class (Environment)
    def get_gui_mode_env(self):
        return self

    def checkpoint(self):
        raise Exception('Not implemented')

    def close(self):
        raise Exception('Not implemented')

# class EnvGym(Environment):
#     def __init__(self, env_name: str = "CartPole-v1"):
#         self.env_name = env_name
#         self.env = gym.make(env_name)
#
#     def get_observation_space(self):
#         return self.env.observation_space.shape[0]
#
#     def get_action_space(self):
#         return self.env.action_space.n
#
#     def step(self, action) -> ActionResult:
#         new_state, reward, done, _, _ = self.env.step(action)
#         # self.env.render()
#         return ActionResult(new_state=new_state, reward=reward, done=done)
#
#     def sample(self):
#         return self.env.action_space.sample()
#
#     def reset(self):
#         return self.env.reset()[0]
#
#     def get_gui_mode_env(self):
#         self.env = gym.make(self.env_name, render_mode='human')
#         return self
#
#     def checkpoint(self):
#         pass
#
#     def close(self):
#         self.env.close()
