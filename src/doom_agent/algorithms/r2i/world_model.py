"""R2I World Model: replaces DreamerV3's GRU with Selective SSM (Mamba-style) blocks."""

from typing import Dict, List, Optional, Tuple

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
from doom_agent.common.backbones import ImpalaConvEncoder, SelectiveSSMStack


class R2IWorldModel(nn.Module):
    """
    Recall-to-Imagine World Model using a Selective SSM stack as the recurrent
    backbone paired with discrete stochastic latents (stoch_dim x discrete_classes).
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        action_dim: int = 12,
        d_model: int = 256,
        ssm_layers: int = 2,
        ssm_state_dim: int = 16,
        stoch_dim: int = 16,
        discrete_classes: int = 16,
        vector_dim: int = 0,
    ):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.stoch_dim = int(stoch_dim)
        self.discrete_classes = int(discrete_classes)
        self.stoch_flat_dim = self.stoch_dim * self.discrete_classes
        self.feat_dim = self.d_model + self.stoch_flat_dim
        self.vector_dim = int(vector_dim)

        self.encoder = ImpalaConvEncoder(
            obs_shape=self.obs_shape,
            embed_dim=self.d_model,
            vector_dim=self.vector_dim,
            simba_blocks=1,
        )
        self.in_proj = nn.Sequential(
            nn.Linear(self.stoch_flat_dim + self.action_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )
        self.ssm = SelectiveSSMStack(
            d_model=self.d_model,
            n_layers=ssm_layers,
            d_state=ssm_state_dim,
        )
        self.prior_head = nn.Linear(self.d_model, self.stoch_flat_dim)
        self.post_head = nn.Sequential(
            nn.Linear(self.d_model + self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.stoch_flat_dim),
        )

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
        self.vec_decoder = (
            nn.Linear(self.feat_dim, self.vector_dim) if self.vector_dim > 0 else None
        )

    def initial_state(self, batch_size: int, device: torch.device) -> dict:
        return {
            "deter": torch.zeros((batch_size, self.d_model), device=device, dtype=torch.float32),
            "stoch": torch.zeros(
                (batch_size, self.stoch_dim, self.discrete_classes), device=device, dtype=torch.float32
            ),
            "ssm_states": self.ssm.initial_state(batch_size, device),
        }

    def get_feat(self, state: dict) -> torch.Tensor:
        stoch_flat = state["stoch"].reshape(*state["stoch"].shape[:-2], self.stoch_flat_dim)
        return torch.cat([state["deter"], stoch_flat], dim=-1)

    def img_step(
        self,
        prev_state: dict,
        prev_action_oh: torch.Tensor,
        reset: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> dict:
        """Prior transition step in imagination using SSM memory."""
        b = prev_action_oh.shape[0]
        prev_stoch = prev_state["stoch"].reshape(b, self.stoch_flat_dim)
        if reset is not None:
            mask = (1.0 - reset.float()).unsqueeze(-1)
            prev_stoch = prev_stoch * mask
            prev_action_oh = prev_action_oh * mask

        ssm_in = self.in_proj(torch.cat([prev_stoch, prev_action_oh], dim=-1))
        deter, next_ssm_states = self.ssm.step(ssm_in, prev_state["ssm_states"], reset=reset)
        prior_logits = self.prior_head(deter).reshape(b, self.stoch_dim, self.discrete_classes)
        stoch = sample_straight_through_categorical(prior_logits, deterministic=deterministic)
        return {
            "deter": deter,
            "stoch": stoch,
            "logits": prior_logits,
            "ssm_states": next_ssm_states,
        }

    def obs_step(
        self,
        prev_state: Optional[dict],
        prev_action_oh: Optional[torch.Tensor],
        embed: torch.Tensor,
        is_first: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[dict, dict]:
        """Posterior observation step incorporating visual/multimodal embedding."""
        b = embed.shape[0]
        if prev_state is None:
            prev_state = self.initial_state(b, embed.device)
        if prev_action_oh is None:
            prev_action_oh = torch.zeros((b, self.action_dim), device=embed.device, dtype=torch.float32)

        prior = self.img_step(prev_state, prev_action_oh, reset=is_first, deterministic=deterministic)
        post_logits = self.post_head(torch.cat([prior["deter"], embed], dim=-1)).reshape(
            b, self.stoch_dim, self.discrete_classes
        )
        post_stoch = sample_straight_through_categorical(post_logits, deterministic=deterministic)
        post = {
            "deter": prior["deter"],
            "stoch": post_stoch,
            "logits": post_logits,
            "ssm_states": prior["ssm_states"],
        }
        return post, prior

    def observe_sequence(
        self,
        obs_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        is_first_seq: torch.Tensor,
        vector_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[dict, dict, List[dict]]:
        """Roll out posterior & prior over `(B, T, ...)` sequences."""
        b, t = actions_seq.shape
        embeds = self.encoder(obs_seq, vector=vector_seq)
        actions_oh = F.one_hot(actions_seq.long(), self.action_dim).float()

        state = self.initial_state(b, obs_seq.device)
        prev_action = torch.zeros((b, self.action_dim), device=obs_seq.device, dtype=torch.float32)

        post_deters, post_stochs, post_logits = [], [], []
        prior_logits = []
        step_states = []

        for step_idx in range(t):
            post, prior = self.obs_step(state, prev_action, embeds[:, step_idx], is_first_seq[:, step_idx])
            post_deters.append(post["deter"])
            post_stochs.append(post["stoch"])
            post_logits.append(post["logits"])
            prior_logits.append(prior["logits"])
            step_states.append({
                "deter": post["deter"].detach(),
                "stoch": post["stoch"].detach(),
                "ssm_states": [s.detach() for s in post["ssm_states"]],
            })
            state = post
            prev_action = actions_oh[:, step_idx]

        post_seq = {
            "deter": torch.stack(post_deters, dim=1),
            "stoch": torch.stack(post_stochs, dim=1),
            "logits": torch.stack(post_logits, dim=1),
        }
        prior_seq = {"logits": torch.stack(prior_logits, dim=1)}
        return post_seq, prior_seq, step_states

    def compute_loss(self, batch: Dict[str, torch.Tensor]):
        obs = batch["obs"]
        actions = batch["action"]
        rewards = batch["reward"]
        dones = batch["done"]
        is_first = batch["is_first"]
        vectors = batch.get("vector")

        post_seq, prior_seq, step_states = self.observe_sequence(obs, actions, is_first, vector_seq=vectors)
        feats = self.get_feat(post_seq)

        target_img = obs.float() / 255.0
        recon_img = self.decoder(feats)
        image_loss = F.mse_loss(recon_img, target_img)

        pred_reward_symlog = self.reward_head(feats).squeeze(-1)
        reward_loss = F.mse_loss(pred_reward_symlog, symlog(rewards))

        cont_logits = self.cont_head(feats).squeeze(-1)
        cont_targets = 1.0 - dones.float()
        cont_loss = F.binary_cross_entropy_with_logits(cont_logits, cont_targets)

        kl_loss, dyn_loss, rep_loss = balanced_kl_loss(post_seq["logits"], prior_seq["logits"])
        total_loss = image_loss + reward_loss + cont_loss + kl_loss

        if self.vec_decoder is not None and vectors is not None:
            vec_loss = F.mse_loss(self.vec_decoder(feats), symlog(vectors))
            total_loss = total_loss + vec_loss

        metrics = {
            "model_loss": float(total_loss.detach().item()),
            "image_loss": float(image_loss.detach().item()),
            "reward_loss": float(reward_loss.detach().item()),
            "cont_loss": float(cont_loss.detach().item()),
            "dyn_loss": float(dyn_loss.detach().item()),
            "rep_loss": float(rep_loss.detach().item()),
        }
        return total_loss, post_seq, step_states, metrics

    def predict_reward_and_continue(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        reward = symexp(self.reward_head(feat).squeeze(-1))
        cont = torch.sigmoid(self.cont_head(feat).squeeze(-1))
        return reward, cont
