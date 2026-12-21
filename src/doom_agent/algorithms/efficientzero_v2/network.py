"""EfficientZero V2 Network: Representation, Latent Dynamics, Prediction, and SimSiam Consistency."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from doom_agent.common.backbones import ImpalaConvEncoder, VSimBaBlock


class EfficientZeroV2Network(nn.Module):
    """
    Core MuZero / EfficientZero V2 neural architecture:
    - Representation `h(o_t) -> s_t`
    - Dynamics `g(s_t, a_t) -> (s_{t+1}, reward_symlog)`
    - Prediction `f(s_t) -> (policy_logits, value_symlog)`
    - Self-supervised SimSiam consistency projector/predictor
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        action_dim: int = 12,
        latent_dim: int = 256,
        vector_dim: int = 0,
        simba_blocks: int = 2,
    ):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.vector_dim = int(vector_dim)

        # Representation h(o) -> s
        self.representation = ImpalaConvEncoder(
            obs_shape=self.obs_shape,
            embed_dim=self.latent_dim,
            vector_dim=self.vector_dim,
            simba_blocks=simba_blocks,
        )

        # Latent Dynamics g(s, a) -> (s', r)
        self.dyn_in = nn.Sequential(
            nn.Linear(self.latent_dim + self.action_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.SiLU(),
        )
        self.dyn_res = VSimBaBlock(self.latent_dim)
        self.dyn_norm = nn.LayerNorm(self.latent_dim)
        self.reward_head = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim // 2),
            nn.LayerNorm(self.latent_dim // 2),
            nn.SiLU(),
            nn.Linear(self.latent_dim // 2, 1),
        )

        # Prediction f(s) -> (policy_logits, value_symlog)
        self.policy_head = nn.Sequential(
            VSimBaBlock(self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, self.action_dim),
        )
        self.value_head = nn.Sequential(
            VSimBaBlock(self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, 1),
        )

        # SimSiam temporal consistency (EfficientZero)
        self.projector = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.SiLU(),
            nn.Linear(self.latent_dim, self.latent_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim // 2),
            nn.LayerNorm(self.latent_dim // 2),
            nn.SiLU(),
            nn.Linear(self.latent_dim // 2, self.latent_dim),
        )

    def represent(self, obs: torch.Tensor, vector: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.representation(obs, vector=vector)

    def dynamics(self, latent: torch.Tensor, action_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        action_oh = F.one_hot(action_idx.long(), self.action_dim).float()
        x = self.dyn_in(torch.cat([latent, action_oh], dim=-1))
        next_latent = self.dyn_norm(latent + self.dyn_res(x))
        reward_symlog = self.reward_head(next_latent).squeeze(-1)
        return next_latent, reward_symlog

    def predict(self, latent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        policy_logits = self.policy_head(latent)
        value_symlog = self.value_head(latent).squeeze(-1)
        return policy_logits, value_symlog

    def consistency_loss(self, pred_latent: torch.Tensor, target_latent: torch.Tensor) -> torch.Tensor:
        """SimSiam negative cosine similarity aligning imagined and encoded latent states."""
        p = F.normalize(self.predictor(self.projector(pred_latent)), dim=-1)
        with torch.no_grad():
            z = F.normalize(self.projector(target_latent.detach()), dim=-1)
        return -(p * z).sum(dim=-1).mean()
