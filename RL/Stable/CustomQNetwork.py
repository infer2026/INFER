from typing import Any, Optional

import torch
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork
from torch import nn

from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, create_mlp
from stable_baselines3.common.type_aliases import PyTorchObs
from stable_baselines3.common.utils import spaces


class CustomQNetwork(QNetwork):

    def __init__(self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        net_arch: Optional[list[int]] = None,
        activation_fn: type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
    ) -> None:
        super(BasePolicy, self).__init__(
            observation_space,
            action_space,
            features_extractor=features_extractor,
            normalize_images=normalize_images,
        )

        if net_arch is None:
            net_arch = [256, 256]

        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.features_dim = features_dim
        action_dim = int(self.action_space.n)  # number of actions
        self.hidden_space = 256
        # q_net = create_mlp(self.features_dim, action_dim, self.net_arch, self.activation_fn)
        q_net = [
            nn.LayerNorm(observation_space.shape[0]),
            nn.Linear(observation_space.shape[0], self.hidden_space),
            nn.BatchNorm1d(self.hidden_space, eps=1e-3),
            nn.Softplus(),
            nn.Linear(self.hidden_space, self.hidden_space),
            nn.BatchNorm1d(self.hidden_space, eps=1e-3),
            nn.Softplus(),
            nn.Linear(self.hidden_space, action_dim),
            nn.BatchNorm1d(action_dim, eps=1e-3),
            nn.Softplus()
        ]
        for module in q_net:
            if isinstance(module, nn.Linear):
                torch.nn.init.kaiming_uniform_(module.weight, nonlinearity='leaky_relu')
        self.q_net = nn.Sequential(*q_net)
    #
    # def forward(self, obs: PyTorchObs) -> torch.Tensor:
    #     """
    #     Predict the q-values.
    #
    #     :param obs: Observation
    #     :return: The estimated Q-Value for each action.
    #     """
    #     return self.q_net(self.extract_features(obs, self.features_extractor))
    #
    # def _predict(self, observation: PyTorchObs, deterministic: bool = True) -> torch.Tensor:
    #     q_values = self(observation)
    #     # Greedy action
    #     action = q_values.argmax(dim=1).reshape(-1)
    #     return action
    #
    # def _get_constructor_parameters(self) -> dict[str, Any]:
    #     data = super()._get_constructor_parameters()
    #
    #     data.update(
    #         dict(
    #             net_arch=self.net_arch,
    #             features_dim=self.features_dim,
    #             activation_fn=self.activation_fn,
    #             features_extractor=self.features_extractor,
    #         )
    #     )
    #     return data
    #

class CustomDQNPolicy(DQNPolicy):

    def make_q_net(self) -> QNetwork:
        # Make sure we always have separate networks for features extractors etc
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return CustomQNetwork(**net_args).to(self.device)
