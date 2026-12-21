"""Mamba-PPO Actor-Critic network built on IMPALA CNN, V-SimBa, and Selective SSM."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from doom_agent.common.backbones import ImpalaConvEncoder, SelectiveSSMStack, VSimBaBlock


class MambaActorCritic(nn.Module):
    """Discrete Actor-Critic with IMPALA+V-SimBa visual encoder and Mamba-style SSM memory."""

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        action_dim: int = 12,
        embed_dim: int = 256,
        ssm_layers: int = 2,
        ssm_state_dim: int = 16,
        vector_dim: int = 0,
        simba_blocks: int = 2,
    ):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.action_dim = int(action_dim)
        self.embed_dim = int(embed_dim)
        self.vector_dim = int(vector_dim)

        self.encoder = ImpalaConvEncoder(
            obs_shape=self.obs_shape,
            embed_dim=self.embed_dim,
            vector_dim=self.vector_dim,
            simba_blocks=simba_blocks,
        )
        self.ssm = SelectiveSSMStack(
            d_model=self.embed_dim,
            n_layers=ssm_layers,
            d_state=ssm_state_dim,
        )
        self.policy_head = nn.Sequential(
            VSimBaBlock(self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.action_dim),
        )
        self.value_head = nn.Sequential(
            VSimBaBlock(self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, 1),
        )
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy_head[-1].bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)

    def initial_state(self, batch_size: int, device: torch.device) -> List[torch.Tensor]:
        return self.ssm.initial_state(batch_size, device)

    def step(
        self,
        obs: torch.Tensor,
        states: Optional[List[torch.Tensor]] = None,
        reset: Optional[torch.Tensor] = None,
        vector: Optional[torch.Tensor] = None,
    ) -> Tuple[Categorical, torch.Tensor, List[torch.Tensor]]:
        """Single-step forward for batched online collection `(N, H, W, C)`."""
        embed = self.encoder(obs, vector=vector)
        hidden, next_states = self.ssm.step(embed, states=states, reset=reset)
        logits = self.policy_head(hidden)
        value = self.value_head(hidden).squeeze(-1)
        return Categorical(logits=logits), value, next_states

    def evaluate_sequences(
        self,
        obs_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        resets_seq: torch.Tensor,
        init_states: Optional[List[torch.Tensor]] = None,
        vector_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate `(B, T, ...)` rollout chunks in sequence order while resetting
        SSM memory at episode boundaries.
        Returns `(log_probs, entropy, values)` each of shape `(B, T)`.
        """
        embeds = self.encoder(obs_seq, vector=vector_seq)
        hidden, _ = self.ssm(embeds, states=init_states, resets=resets_seq)
        dist = Categorical(logits=self.policy_head(hidden))
        log_probs = dist.log_prob(actions_seq)
        entropy = dist.entropy()
        values = self.value_head(hidden).squeeze(-1)
        return log_probs, entropy, values
