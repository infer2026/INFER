"""
Actor-Critic network architectures for TorchRL PPO agent.

This module provides neural network architectures for PPO-based reinforcement learning,
with support for action masking in discrete action spaces.
"""

from typing import Optional, Tuple, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.distributions as D
import torch.nn.functional as F
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torchrl.modules import ActorCriticOperator, ProbabilisticActor, ValueOperator
from torchrl.modules.distributions import MaskedCategorical
from torchrl.data.tensor_specs import Composite, Categorical


class ExploreKitMaskedCategorical(MaskedCategorical):
    """MaskedCategorical using reduction='none' (PyTorch 2.x; avoids deprecated reduce=False).

    Hardened against the two ways the sampling probability tensor can become invalid
    and trip the ``torch.multinomial`` CUDA assert:
    - non-finite logits from policy divergence (NaN/inf) are sanitized to finite values;
    - an empty action mask (no valid action) falls back to a uniform distribution.
    """

    def __init__(self, *args, logits=None, mask=None, **kwargs):
        if logits is not None:
            logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=-1e9)
        if mask is not None:
            mask = mask.bool()
            empty_rows = ~mask.any(dim=-1, keepdim=True)
            if bool(empty_rows.any()):
                print("Warning: empty outer action mask; falling back to uniform over all actions")
                mask = mask | empty_rows
        super().__init__(*args, logits=logits, mask=mask, **kwargs)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        if self._sparse_mask or not self.use_cross_entropy:
            return super().log_prob(value)

        logits = self.logits
        if logits.ndim > 2:
            logits = logits.permute(0, -1, *range(1, logits.ndim - 1))
        original_value_shape = None
        if logits.ndim == 1 and value.ndim >= 1:
            if value.ndim >= 2:
                original_value_shape = value.shape
                value = value.flatten()
            logits = logits.unsqueeze(0).expand(value.shape + logits.shape)
        result = -F.cross_entropy(logits, value, reduction="none")
        if original_value_shape is not None:
            result = result.unflatten(0, original_value_shape)
        result = torch.where(torch.isfinite(result), result, self.neg_inf)
        return result


class TorchRLActorCritic(nn.Module):
    """
    Actor-Critic network for PPO with action masking support.
    
    Architecture matches the CustomActorCriticPolicy from Stable Baselines3 implementation:
    - Separate actor and critic networks
    - Configurable hidden layer architecture
    - Tanh activation by default
    - Action masking via MaskedCategorical distribution
    """
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        net_arch: Optional[Dict[str, list]] = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
    ):
        super().__init__()
        
        if net_arch is None:
            net_arch = {"pi": [256, 256], "vf": [256, 256]}
        
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.net_arch = net_arch
        self.activation_fn = activation_fn
        
        # Build actor network (policy)
        self.actor_net = self._build_mlp(
            observation_dim, 
            net_arch.get("pi", [256, 256]),
            action_dim
        )
        
        # Build critic network (value function)
        self.critic_net = self._build_mlp(
            observation_dim,
            net_arch.get("vf", [256, 256]),
            1  # Single value output
        )
        
        # Initialize weights
        if ortho_init:
            self._ortho_init()
    
    def _build_mlp(self, input_dim: int, hidden_sizes: list, output_dim: int) -> nn.Sequential:
        """Build a multi-layer perceptron with LayerNorm and dropout before the output head."""
        layers = []
        last_dim = input_dim
        
        for size in hidden_sizes:
            layers.append(nn.Linear(last_dim, size))
            layers.append(nn.LayerNorm(size))
            layers.append(self.activation_fn())
            last_dim = size
        
        layers.append(nn.Dropout(p=0.1))
        layers.append(nn.Linear(last_dim, output_dim))
        return nn.Sequential(*layers)
    
    def _ortho_init(self):
        """Apply orthogonal initialization to linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        
        # Initialize output layers with smaller gain
        for net in [self.actor_net, self.critic_net]:
            last_layer = net[-1]
            if isinstance(last_layer, nn.Linear):
                nn.init.orthogonal_(last_layer.weight, gain=0.01)
                nn.init.constant_(last_layer.bias, 0.0)
    
    def forward(self, observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through both actor and critic networks.
        
        Args:
            observation: Environment observation tensor
            
        Returns:
            Tuple of (action_logits, value_estimate)
        """
        action_logits = self.actor_net(observation)
        value = self.critic_net(observation)
        return action_logits, value
    
    def get_action_logits(self, observation: torch.Tensor) -> torch.Tensor:
        """Get action logits from the actor network."""
        return self.actor_net(observation)
    
    def get_value(self, observation: torch.Tensor) -> torch.Tensor:
        """Get value estimate from the critic network."""
        return self.critic_net(observation)


class MaskedCategoricalActor(nn.Module):
    """
    Actor module that uses MaskedCategorical for action selection.
    
    This module handles action masking by:
    1. Computing logits from the policy network
    2. Applying the action mask to invalidate unavailable actions
    3. Sampling from the masked categorical distribution
    """
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        net_arch: Optional[list] = None,
        activation_fn: type[nn.Module] = nn.Tanh,
    ):
        super().__init__()
        
        if net_arch is None:
            net_arch = [256, 256]
        
        self.action_dim = action_dim
        
        # Build policy network
        layers = []
        last_dim = observation_dim
        
        for size in net_arch:
            layers.append(nn.Linear(last_dim, size))
            layers.append(activation_fn())
            last_dim = size
        
        layers.append(nn.Linear(last_dim, action_dim))
        self.policy_net = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        
        # Initialize output layer with smaller gain
        last_layer = self.policy_net[-1]
        if isinstance(last_layer, nn.Linear):
            nn.init.orthogonal_(last_layer.weight, gain=0.01)
            nn.init.constant_(last_layer.bias, 0.0)
    
    def forward(self, observation: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass to get action logits.
        
        Args:
            observation: Environment observation tensor
            action_mask: Optional mask tensor (1 for valid actions, 0 for invalid)
            
        Returns:
            Action logits with mask applied if provided
        """
        logits = self.policy_net(observation)
        
        if action_mask is not None:
            # Apply mask: set invalid actions to large negative value
            logits = logits.masked_fill(action_mask == 0, float('-inf'))
        
        return logits


def create_masked_categorical_actor(
    observation_spec: Composite,
    action_spec: Categorical,
    net_arch: Optional[list] = None,
    activation_fn: type[nn.Module] = nn.Tanh,
    device: Optional[torch.device] = None,
) -> ProbabilisticActor:
    """
    Create a ProbabilisticActor with MaskedCategorical distribution.
    
    This is the recommended way to create an actor for discrete action spaces
    with action masking in TorchRL.
    
    Args:
        observation_spec: TorchRL observation specification
        action_spec: TorchRL action specification
        net_arch: Network architecture (hidden layer sizes)
        activation_fn: Activation function class
        device: Torch device
        
    Returns:
        ProbabilisticActor configured with MaskedCategorical distribution
    """
    observation_dim = observation_spec["observation"].shape[0]
    action_dim = action_spec.n
    
    # Create the underlying network
    module = MaskedCategoricalActor(
        observation_dim=observation_dim,
        action_dim=action_dim,
        net_arch=net_arch,
        activation_fn=activation_fn,
    )
    
    if device is not None:
        module = module.to(device)
    
    actor_td = TensorDictModule(
        module,
        in_keys=["observation", "action_mask"],
        out_keys=["logits"],
    )
    actor = ProbabilisticActor(
        module=actor_td,
        in_keys={"logits": "logits", "mask": "action_mask"},
        out_keys=["action"],
        spec=action_spec,
        distribution_class=ExploreKitMaskedCategorical,
        return_log_prob=True,
    )
    
    return actor


def create_actor_critic_operator(
    observation_spec: Composite,
    action_spec: Categorical,
    net_arch: Optional[Dict[str, list]] = None,
    activation_fn: type[nn.Module] = nn.Tanh,
    device: Optional[torch.device] = None,
) -> Tuple[ProbabilisticActor, ValueOperator]:
    """
    Create an Actor-Critic operator pair for PPO.
    
    Args:
        observation_spec: TorchRL observation specification
        action_spec: TorchRL action specification
        net_arch: Network architecture dict with 'pi' and 'vf' keys
        activation_fn: Activation function class
        device: Torch device
        
    Returns:
        Tuple of (actor, critic) operators
    """
    observation_dim = observation_spec["observation"].shape[0]
    action_dim = action_spec.n
    
    # Create shared actor-critic network
    actor_critic = TorchRLActorCritic(
        observation_dim=observation_dim,
        action_dim=action_dim,
        net_arch=net_arch,
        activation_fn=activation_fn,
    )
    
    if device is not None:
        actor_critic = actor_critic.to(device)
    
    # Create actor wrapper
    class ActorModule(nn.Module):
        """Wrapper to extract actor logits from actor-critic network."""
        def __init__(self, actor_critic):
            super().__init__()
            self.actor_critic = actor_critic
        
        def forward(self, observation, action_mask=None):
            return self.actor_critic.get_action_logits(observation)
    
    actor_td = TensorDictModule(
        ActorModule(actor_critic),
        in_keys=["observation", "action_mask"],
        out_keys=["logits"],
    )
    actor = ProbabilisticActor(
        module=actor_td,
        in_keys={"logits": "logits", "mask": "action_mask"},
        out_keys=["action"],
        spec=action_spec,
        distribution_class=ExploreKitMaskedCategorical,
        return_log_prob=True,
    )

    class CriticModule(nn.Module):
        """Wrapper to extract value from actor-critic network."""

        def __init__(self, actor_critic):
            super().__init__()
            self.actor_critic = actor_critic

        def forward(self, observation):
            return self.actor_critic.get_value(observation)

    critic = ValueOperator(
        module=TensorDictModule(
            CriticModule(actor_critic),
            in_keys=["observation"],
            out_keys=["state_value"],
        ),
        in_keys=["observation"],
    )
    
    return actor, critic, actor_critic
