"""
TWISTER World Model (ICLR 2025):
Causal Stochastic Transformer World Model + Action-Conditioned Contrastive
Predictive Coding (AC-CPC) multi-step InfoNCE objective.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from doom_agent.algorithms.world_models.common import (
    VisualDecoder,
    balanced_kl_loss,
    sample_straight_through_categorical,
    symexp,
    symlog,
)
from doom_agent.common.backbones import ImpalaConvEncoder


class TWISTERWorldModel(nn.Module):
    """
    Causal Transformer World Model with discrete stochastic tokens and
    Action-Conditioned Contrastive Predictive Coding (AC-CPC) over future horizons.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        action_dim: int = 12,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 3,
        max_context: int = 64,
        stoch_dim: int = 16,
        discrete_classes: int = 16,
        cpc_horizon: int = 6,
        cpc_scale: float = 0.5,
        vector_dim: int = 0,
    ):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.max_context = int(max_context)
        self.stoch_dim = int(stoch_dim)
        self.discrete_classes = int(discrete_classes)
        self.stoch_flat_dim = self.stoch_dim * self.discrete_classes
        self.feat_dim = self.d_model + self.stoch_flat_dim
        self.cpc_horizon = int(cpc_horizon)
        self.cpc_scale = float(cpc_scale)
        self.vector_dim = int(vector_dim)

        self.encoder = ImpalaConvEncoder(
            obs_shape=self.obs_shape,
            embed_dim=self.d_model,
            vector_dim=self.vector_dim,
            simba_blocks=1,
        )
        self.post_head = nn.Linear(self.d_model, self.stoch_flat_dim)
        self.token_proj = nn.Sequential(
            nn.Linear(self.stoch_flat_dim + self.action_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )
        self.pos_emb = nn.Embedding(self.max_context, self.d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=self.d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.prior_head = nn.Linear(self.d_model, self.stoch_flat_dim)

        self.decoder = VisualDecoder(self.feat_dim, self.obs_shape)
        self.reward_head = nn.Sequential(
            nn.Linear(self.feat_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 1),
        )
        self.cont_head = nn.Sequential(
            nn.Linear(self.feat_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 1),
        )

        # Action-Conditioned Contrastive Predictive Coding (AC-CPC) heads
        self.cpc_action_gru = nn.GRU(self.action_dim, self.d_model, batch_first=True)
        self.cpc_query_proj = nn.Linear(self.d_model * 2, self.d_model)
        self.cpc_key_proj = nn.Linear(self.d_model, self.d_model)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)

    def encode_posterior(
        self,
        obs: torch.Tensor,
        vector: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embeds = self.encoder(obs, vector=vector)
        logits = self.post_head(embeds).reshape(*embeds.shape[:-1], self.stoch_dim, self.discrete_classes)
        stoch = sample_straight_through_categorical(logits, deterministic=deterministic)
        return embeds, stoch, logits

    def run_transformer(self, tokens: torch.Tensor) -> torch.Tensor:
        """Apply causal Transformer over `(B, L, d_model)` token sequence."""
        seq_len = tokens.shape[1]
        if seq_len > self.max_context:
            tokens = tokens[:, -self.max_context :]
            seq_len = self.max_context
        positions = torch.arange(seq_len, device=tokens.device)
        x = tokens + self.pos_emb(positions).unsqueeze(0)
        return self.transformer(x, mask=self._causal_mask(seq_len, tokens.device))

    def _compute_ac_cpc_loss(
        self,
        hidden_seq: torch.Tensor,
        target_embeds: torch.Tensor,
        actions_oh: torch.Tensor,
    ) -> torch.Tensor:
        """
        Action-Conditioned Contrastive Predictive Coding (InfoNCE) predicting
        `k`-step future visual embeddings conditioned on intervening action sequences.
        """
        b, t, d = hidden_seq.shape
        max_k = min(self.cpc_horizon, t - 1)
        if max_k <= 0 or b < 2:
            return torch.zeros((), device=hidden_seq.device)

        losses = []
        for k in range(1, max_k + 1):
            src_h = hidden_seq[:, : t - k]                    # (B, L, D)
            tgt_e = target_embeds[:, k:].detach()             # (B, L, D)
            act_win = actions_oh[:, : t - k]                  # (B, L, A)
            act_enc, _ = self.cpc_action_gru(act_win)         # (B, L, D)

            queries = F.normalize(self.cpc_query_proj(torch.cat([src_h, act_enc], dim=-1)), dim=-1)
            keys = F.normalize(self.cpc_key_proj(tgt_e), dim=-1)

            # Flatten (B*L, D) and compute in-batch InfoNCE
            q_flat = queries.reshape(-1, d)
            k_flat = keys.reshape(-1, d)
            sim_logits = (q_flat @ k_flat.T) / 0.1
            labels = torch.arange(q_flat.shape[0], device=hidden_seq.device)
            losses.append(F.cross_entropy(sim_logits, labels))

        return torch.stack(losses).mean()

    def compute_loss(self, batch: Dict[str, torch.Tensor]):
        obs = batch["obs"]
        actions = batch["action"]
        rewards = batch["reward"]
        dones = batch["done"]
        vectors = batch.get("vector")

        b, t = actions.shape
        embeds, post_stoch, post_logits = self.encode_posterior(obs, vector=vectors)
        actions_oh = F.one_hot(actions.long(), self.action_dim).float()

        # Shift token inputs by 1 so hidden[:, t] predicts state t from history <= t-1
        stoch_flat = post_stoch.reshape(b, t, self.stoch_flat_dim)
        prev_stoch = torch.cat([torch.zeros_like(stoch_flat[:, :1]), stoch_flat[:, :-1]], dim=1)
        prev_act = torch.cat([torch.zeros_like(actions_oh[:, :1]), actions_oh[:, :-1]], dim=1)

        tokens = self.token_proj(torch.cat([prev_stoch, prev_act], dim=-1))
        hidden = self.run_transformer(tokens)
        prior_logits = self.prior_head(hidden).reshape(b, t, self.stoch_dim, self.discrete_classes)

        feats = torch.cat([hidden, stoch_flat], dim=-1)
        recon_img = self.decoder(feats)
        image_loss = F.mse_loss(recon_img, obs.float() / 255.0)
        reward_loss = F.mse_loss(self.reward_head(feats).squeeze(-1), symlog(rewards))
        cont_loss = F.binary_cross_entropy_with_logits(
            self.cont_head(feats).squeeze(-1), 1.0 - dones.float()
        )
        kl_loss, dyn_loss, rep_loss = balanced_kl_loss(post_logits, prior_logits)
        ac_cpc_loss = self._compute_ac_cpc_loss(hidden, embeds, actions_oh)

        total_loss = image_loss + reward_loss + cont_loss + kl_loss + self.cpc_scale * ac_cpc_loss
        metrics = {
            "model_loss": float(total_loss.detach().item()),
            "image_loss": float(image_loss.detach().item()),
            "reward_loss": float(reward_loss.detach().item()),
            "cont_loss": float(cont_loss.detach().item()),
            "dyn_loss": float(dyn_loss.detach().item()),
            "rep_loss": float(rep_loss.detach().item()),
            "ac_cpc_loss": float(ac_cpc_loss.detach().item()),
        }
        return total_loss, feats, tokens.detach(), stoch_flat.detach(), metrics

    def predict_reward_and_continue(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        reward = symexp(self.reward_head(feat).squeeze(-1))
        cont = torch.sigmoid(self.cont_head(feat).squeeze(-1))
        return reward, cont
