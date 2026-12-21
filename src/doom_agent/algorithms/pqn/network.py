"""PQN Q-Network with IMPALA CNN, V-SimBa LayerNorm stabilization, and optional GRU memory."""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from doom_agent.common.backbones import ImpalaConvEncoder, VSimBaBlock


class PQNNetwork(nn.Module):
    """
    Parallelized Q-Network stabilized by LayerNorm at every hidden block
    (eliminating the need for a target network or replay buffer).
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        action_dim: int = 12,
        embed_dim: int = 256,
        vector_dim: int = 0,
        simba_blocks: int = 2,
        use_gru: bool = True,
    ):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.action_dim = int(action_dim)
        self.embed_dim = int(embed_dim)
        self.vector_dim = int(vector_dim)
        self.use_gru = bool(use_gru)

        self.encoder = ImpalaConvEncoder(
            obs_shape=self.obs_shape,
            embed_dim=self.embed_dim,
            vector_dim=self.vector_dim,
            simba_blocks=simba_blocks,
        )
        self.gru = nn.GRUCell(self.embed_dim, self.embed_dim) if self.use_gru else None
        self.q_head = nn.Sequential(
            VSimBaBlock(self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.action_dim),
        )

    def initial_state(self, batch_size: int, device: torch.device) -> Optional[torch.Tensor]:
        if not self.use_gru:
            return None
        return torch.zeros((batch_size, self.embed_dim), dtype=torch.float32, device=device)

    def step(
        self,
        obs: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        reset: Optional[torch.Tensor] = None,
        vector: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Single-step forward `(N, H, W, C)` -> `(q_values (N, A), next_state)`."""
        feat = self.encoder(obs, vector=vector)
        if not self.use_gru:
            return self.q_head(feat), None

        if state is None:
            state = self.initial_state(feat.shape[0], feat.device)
        if reset is not None:
            state = state * (1.0 - reset.float()).unsqueeze(-1)
        next_state = self.gru(feat, state)
        return self.q_head(next_state), next_state

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        resets_seq: torch.Tensor,
        vector_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute Q-values over `(B, T, H, W, C)` with episode-boundary resets -> `(B, T, A)`."""
        feats = self.encoder(obs_seq, vector=vector_seq)
        if not self.use_gru:
            return self.q_head(feats)

        b, t, _ = feats.shape
        state = self.initial_state(b, feats.device)
        outputs = []
        for step_idx in range(t):
            state = state * (1.0 - resets_seq[:, step_idx].float()).unsqueeze(-1)
            state = self.gru(feats[:, step_idx], state)
            outputs.append(state)
        hidden = torch.stack(outputs, dim=1)
        return self.q_head(hidden)
