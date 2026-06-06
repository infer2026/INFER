"""
Recurrent Q-Network architectures for TorchRL DRQN agent.

This module provides LSTM-based Q-network architectures for the inner agent,
following the TorchRL DQN with RNN tutorial approach.

Reference: https://docs.pytorch.org/rl/0.6/tutorials/dqn_with_rnn.html
"""

from typing import Optional, Tuple, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from torchrl.modules import QValueActor, SafeModule
from torchrl.data.tensor_specs import Composite, Categorical


class RecurrentQNetwork(nn.Module):
    """
    LSTM-based Q-Network for DRQN (Deep Recurrent Q-Network).
    
    Architecture matches the Q_net from InnerEnvAgent:
    - Linear layers for feature extraction
    - LSTM for temporal dependencies
    - Output layer for Q-values per action
    
    This network maintains hidden state across sequential steps,
    making it suitable for partially observable environments.
    """
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_size: int = 256,
        num_lstm_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.num_lstm_layers = num_lstm_layers
        
        # Feature extraction layers (matching InnerEnvAgent.Q_net)
        self.linear1 = nn.Linear(observation_dim, hidden_size)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.linear12 = nn.Linear(hidden_size, hidden_size)
        self.ln12 = nn.LayerNorm(hidden_size)
        
        # LSTM for temporal processing
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )
        
        # Output layer for Q-values
        self.linear2 = nn.Linear(hidden_size, action_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights with Kaiming uniform initialization."""
        for module in [self.linear1, self.linear12, self.linear2]:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='leaky_relu')
                nn.init.constant_(module.bias, 0.0)
    
    def forward(
        self,
        observation: torch.Tensor,
        hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        episode_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the recurrent Q-network.
        
        Args:
            observation: Observation tensor of shape (batch, seq_len, obs_dim) or (batch, obs_dim)
            hidden_state: Tuple of (h, c) hidden states for LSTM
            episode_lengths: Optional tensor of episode lengths for packed sequences
            
        Returns:
            Tuple of (q_values, new_h, new_c) where:
            - q_values: Q-values for each action (batch, seq_len, action_dim) or (batch, action_dim)
            - new_h: New hidden state h
            - new_c: New hidden state c
        """
        # Handle both single step and sequence inputs
        if observation.dim() == 2:
            # Single step: (batch, obs_dim) -> (batch, 1, obs_dim)
            observation = observation.unsqueeze(1)
            single_step = True
        else:
            single_step = False
        
        batch_size, seq_len, _ = observation.shape
        
        # Initialize hidden state if not provided
        if hidden_state is None:
            hidden_state = self.init_hidden_state(batch_size, observation.device)
        
        h, c = hidden_state
        
        # Feature extraction
        x = F.relu(self.ln1(self.linear1(observation)))
        x = F.relu(self.ln12(self.linear12(x)))
        
        # LSTM processing
        if episode_lengths is not None:
            # Use packed sequences for variable length episodes
            from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
            # pack_padded_sequence requires lengths to be a 1D CPU int64 tensor
            lengths_cpu = episode_lengths.detach().to("cpu", torch.int64)
            packed_x = pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
            packed_output, (new_h, new_c) = self.lstm(packed_x, (h, c))
            x, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=seq_len)
        else:
            x, (new_h, new_c) = self.lstm(x, (h, c))
        
        # Q-value output
        q_values = self.linear2(x)
        
        if single_step:
            # Remove sequence dimension for single step
            q_values = q_values.squeeze(1)
        
        return q_values, new_h, new_c
    
    def init_hidden_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Initialize hidden state for LSTM.
        
        Args:
            batch_size: Batch size
            device: Torch device
            
        Returns:
            Tuple of (h, c) tensors of shape (num_layers, batch, hidden_size)
        """
        h = torch.zeros(self.num_lstm_layers, batch_size, self.hidden_size, device=device)
        c = torch.zeros(self.num_lstm_layers, batch_size, self.hidden_size, device=device)
        return h, c


class RecurrentQValueActor(nn.Module):
    """
    Recurrent Q-Value Actor for DRQN with action masking support.
    
    This module wraps the RecurrentQNetwork and handles:
    - Hidden state management
    - Action masking for valid action selection
    - Epsilon-greedy exploration
    """
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_size: int = 256,
        num_lstm_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.q_network = RecurrentQNetwork(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
            num_lstm_layers=num_lstm_layers,
            dropout=dropout,
        )
        
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        
        # Hidden state storage
        self._hidden_state = None
        self._device = None
    
    def forward(
        self,
        observation: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        episode_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass to get Q-values with optional action masking.
        
        Args:
            observation: Observation tensor
            action_mask: Optional mask tensor (1 for valid actions, 0 for invalid)
            hidden_state: Optional hidden state tuple (h, c)
            episode_lengths: Optional episode lengths for packed sequences
            
        Returns:
            Tuple of (q_values, new_hidden_state)
        """
        if hidden_state is None:
            hidden_state = self._hidden_state
        
        q_values, new_h, new_c = self.q_network(observation, hidden_state, episode_lengths)
        
        # Apply action mask if provided
        if action_mask is not None:
            # Set invalid actions to large negative value
            q_values = q_values.masked_fill(action_mask == 0, float('-inf'))
        
        return q_values, (new_h, new_c)
    
    def init_hidden_state(self, batch_size: int, device: torch.device):
        """Initialize and store hidden state."""
        self._device = device
        self._hidden_state = self.q_network.init_hidden_state(batch_size, device)
        return self._hidden_state
    
    def reset_hidden_state(self, batch_size: int = 1, device: Optional[torch.device] = None):
        """Reset hidden state for new episode."""
        if device is None:
            device = self._device if self._device is not None else torch.device('cpu')
        return self.init_hidden_state(batch_size, device)
    
    def get_greedy_action(
        self,
        observation: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Get greedy action (argmax of Q-values).
        
        Args:
            observation: Single observation tensor
            action_mask: Optional action mask
            hidden_state: Optional hidden state
            
        Returns:
            Tuple of (action, new_hidden_state)
        """
        with torch.no_grad():
            q_values, new_hidden = self.forward(observation, action_mask, hidden_state)
            action = q_values.argmax(dim=-1)
            return action, new_hidden
    
    def sample_action(
        self,
        observation: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        epsilon: float = 0.0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Sample action using epsilon-greedy policy.
        
        Args:
            observation: Single observation tensor
            action_mask: Action mask (required for valid random actions)
            hidden_state: Optional hidden state
            epsilon: Exploration rate (0 = greedy, 1 = random)
            
        Returns:
            Tuple of (action, new_hidden_state)
        """
        with torch.no_grad():
            if np.random.random() < epsilon:
                # Random action from valid actions
                if action_mask is not None:
                    valid_actions = action_mask.nonzero(as_tuple=True)
                    if len(valid_actions[0]) > 0:
                        idx = np.random.randint(len(valid_actions[0]))
                        action = valid_actions[0][idx]
                    else:
                        # Fallback to random from all actions
                        action = torch.tensor(np.random.randint(self.action_dim))
                else:
                    action = torch.tensor(np.random.randint(self.action_dim))
                
                # Still need to forward pass to update hidden state
                _, new_hidden = self.forward(observation, action_mask, hidden_state)
                return action, new_hidden
            else:
                # Greedy action
                return self.get_greedy_action(observation, action_mask, hidden_state)


def create_recurrent_q_value_actor(
    observation_spec: Composite,
    action_spec: Categorical,
    hidden_size: int = 256,
    num_lstm_layers: int = 1,
    dropout: float = 0.0,
    device: Optional[torch.device] = None,
) -> QValueActor:
    """
    Create a QValueActor with recurrent Q-network.
    
    This creates a TorchRL-compatible QValueActor that uses an LSTM-based
    Q-network for handling sequential observations.
    
    Args:
        observation_spec: TorchRL observation specification
        action_spec: TorchRL action specification
        hidden_size: LSTM hidden size
        num_lstm_layers: Number of LSTM layers
        dropout: Dropout probability
        device: Torch device
        
    Returns:
        QValueActor configured with recurrent Q-network
    """
    observation_dim = observation_spec["observation"].shape[0]
    action_dim = action_spec.n
    
    # Create the recurrent Q-network
    q_network = RecurrentQNetwork(
        observation_dim=observation_dim,
        action_dim=action_dim,
        hidden_size=hidden_size,
        num_lstm_layers=num_lstm_layers,
        dropout=dropout,
    )
    
    if device is not None:
        q_network = q_network.to(device)
    
    # Create a wrapper module that handles the TensorDict interface
    class RecurrentQValueModule(SafeModule):
        """SafeModule wrapper for recurrent Q-network."""
        
        def __init__(self, q_network, in_keys, out_keys):
            super().__init__(in_keys=in_keys, out_keys=out_keys)
            self.q_network = q_network
            self._hidden_state = None
        
        def _forward(self, tensordict: TensorDict) -> TensorDict:
            observation = tensordict["observation"]
            action_mask = tensordict.get("action_mask", None)
            
            # Handle hidden state from tensordict or initialize
            if "hidden_h" in tensordict and "hidden_c" in tensordict:
                hidden_state = (tensordict["hidden_h"], tensordict["hidden_c"])
            else:
                batch_size = observation.shape[0]
                hidden_state = self.q_network.init_hidden_state(
                    batch_size, observation.device
                )
            
            q_values, (new_h, new_c) = self.q_network(
                observation, action_mask, hidden_state
            )
            
            # Store Q-values and updated hidden state
            tensordict["q_values"] = q_values
            tensordict["hidden_h"] = new_h
            tensordict["hidden_c"] = new_c
            
            return tensordict
    
    # Create the module
    module = RecurrentQValueModule(
        q_network,
        in_keys=["observation", "action_mask"],
        out_keys=["q_values", "hidden_h", "hidden_c"],
    )
    
    # Create QValueActor
    actor = QValueActor(
        module=module,
        in_keys=["observation", "action_mask"],
        out_keys=["action"],
        spec=action_spec,
    )
    
    return actor, q_network


class EpisodeAwareReplayBuffer:
    """
    Replay buffer that stores and samples complete episodes for RNN training.
    
    This is similar to the HybridReplayBuffer from the original implementation,
    but adapted for TorchRL's TensorDict format.
    """
    
    def __init__(
        self,
        buffer_size: int,
        max_episode_length: int,
        batch_size: int,
        observation_dim: int,
        action_dim: int,
        priority_ratio: float = 0.2,
        device: Optional[torch.device] = None,
    ):
        self.buffer_size = buffer_size
        self.max_episode_length = max_episode_length
        self.batch_size = batch_size
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.priority_ratio = priority_ratio
        self.device = device or torch.device('cpu')
        
        # Storage for episodes
        self.observations = torch.zeros(
            buffer_size, max_episode_length, observation_dim,
            dtype=torch.float32, device=self.device
        )
        self.actions = torch.zeros(
            buffer_size, max_episode_length,
            dtype=torch.long, device=self.device
        )
        self.rewards = torch.zeros(
            buffer_size, max_episode_length,
            dtype=torch.float32, device=self.device
        )
        self.next_observations = torch.zeros(
            buffer_size, max_episode_length, observation_dim,
            dtype=torch.float32, device=self.device
        )
        self.dones = torch.zeros(
            buffer_size, max_episode_length,
            dtype=torch.bool, device=self.device
        )
        self.action_masks = torch.zeros(
            buffer_size, max_episode_length, action_dim,
            dtype=torch.float32, device=self.device
        )
        self.episode_lengths = torch.zeros(
            buffer_size, dtype=torch.long, device=self.device
        )
        self.episode_rewards = torch.zeros(
            buffer_size, dtype=torch.float32, device=self.device
        )
        
        self.pos = 0
        self.size = 0
    
    def add_episode(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
        action_masks: torch.Tensor,
        episode_length: int,
    ):
        """Add a complete episode to the buffer."""
        idx = self.pos % self.buffer_size
        
        episode_len = min(episode_length, self.max_episode_length)
        
        self.observations[idx, :episode_len] = observations[:episode_len]
        self.actions[idx, :episode_len] = actions[:episode_len]
        self.rewards[idx, :episode_len] = rewards[:episode_len]
        self.next_observations[idx, :episode_len] = next_observations[:episode_len]
        self.dones[idx, :episode_len] = dones[:episode_len]
        self.action_masks[idx, :episode_len] = action_masks[:episode_len]
        self.episode_lengths[idx] = episode_len
        self.episode_rewards[idx] = rewards[:episode_len].sum().item()
        
        self.pos += 1
        self.size = min(self.size + 1, self.buffer_size)
    
    def sample(self, lookup_step: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Sample a batch of episodes.
        
        Args:
            lookup_step: Maximum sequence length to sample
            
        Returns:
            Dictionary of tensors with shape (batch, seq_len, ...)
        """
        indices = torch.randint(0, self.size, (self.batch_size,), device=self.device)
        
        batch_observations = self.observations[indices]
        batch_actions = self.actions[indices]
        batch_rewards = self.rewards[indices]
        batch_next_observations = self.next_observations[indices]
        batch_dones = self.dones[indices]
        batch_action_masks = self.action_masks[indices]
        batch_episode_lengths = self.episode_lengths[indices]
        
        if lookup_step is not None:
            max_starts = (batch_episode_lengths - lookup_step).clamp(min=0)
            start_indices = torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
            for i in range(self.batch_size):
                upper = int(max_starts[i].item()) + 1
                start_indices[i] = torch.randint(0, max(upper, 1), (1,), device=self.device).item()
                if start_indices[i] > max_starts[i]:
                    start_indices[i] = max_starts[i]

            seq_len = lookup_step
            arange = torch.arange(seq_len, device=self.device).unsqueeze(0)
            gather_idx = start_indices.unsqueeze(1) + arange
            last_valid = (batch_episode_lengths - 1).unsqueeze(1)
            gather_idx = torch.minimum(gather_idx, last_valid)
            gather_idx = gather_idx.clamp(max=self.max_episode_length - 1)
            valid = (arange < batch_episode_lengths.unsqueeze(1))

            def _gather_episode_dim(tensor: torch.Tensor) -> torch.Tensor:
                idx = gather_idx.unsqueeze(-1).expand(-1, -1, tensor.shape[-1])
                gathered = torch.gather(tensor, 1, idx)
                return gathered * valid.unsqueeze(-1).to(tensor.dtype)

            batch_observations = _gather_episode_dim(batch_observations)
            batch_actions = torch.gather(batch_actions, 1, gather_idx) * valid
            batch_rewards = torch.gather(batch_rewards, 1, gather_idx) * valid.to(batch_rewards.dtype)
            batch_next_observations = _gather_episode_dim(batch_next_observations)
            batch_dones = torch.gather(batch_dones, 1, gather_idx) & valid
            batch_action_masks = _gather_episode_dim(batch_action_masks)
            batch_episode_lengths = valid.sum(dim=1).clamp(min=1)

        return {
            "observation": batch_observations,
            "action": batch_actions,
            "reward": batch_rewards,
            "next_observation": batch_next_observations,
            "done": batch_dones,
            "action_mask": batch_action_masks,
            "episode_length": batch_episode_lengths,
        }
    
    def __len__(self):
        return self.size