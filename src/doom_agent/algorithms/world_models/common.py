"""
Shared World Model primitives for R2I and TWISTER:
- symlog / symexp scaling
- unimix straight-through categorical latents & KL balancing (dyn/rep losses)
- VisualDecoder for RGB/grayscale image reconstruction
- ImaginationActorCritic trained via reinforce + lambda-returns over imagined rollouts
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, OneHotCategorical

from doom_agent.common.backbones import VSimBaBlock


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


def unimix_logits(logits: torch.Tensor, unimix_ratio: float = 0.01) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    probs = probs * (1.0 - unimix_ratio) + unimix_ratio / logits.shape[-1]
    return torch.log(torch.clamp(probs, min=1e-8))


def sample_straight_through_categorical(
    logits: torch.Tensor,
    unimix_ratio: float = 0.01,
    deterministic: bool = False,
) -> torch.Tensor:
    """
    Sample discrete categorical latent `(..., stoch_dim, discrete_classes)`
    using straight-through gradient estimator.
    """
    mixed = unimix_logits(logits, unimix_ratio)
    probs = F.softmax(mixed, dim=-1)
    if deterministic:
        idx = torch.argmax(probs, dim=-1)
        sample = F.one_hot(idx, num_classes=logits.shape[-1]).float()
    else:
        sample = OneHotCategorical(logits=mixed).sample()
    return sample + probs - probs.detach()


def balanced_kl_loss(
    post_logits: torch.Tensor,
    prior_logits: torch.Tensor,
    free_nats: float = 1.0,
    dyn_scale: float = 0.5,
    rep_scale: float = 0.1,
    unimix_ratio: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DreamerV3-style KL balancing between posterior and prior categorical latents."""
    post_l = unimix_logits(post_logits, unimix_ratio)
    prior_l = unimix_logits(prior_logits, unimix_ratio)

    def _kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
        p = F.softmax(p_logits, dim=-1)
        kl = (p * (p_logits - q_logits)).sum(dim=-1).sum(dim=-1)  # sum over classes & stoch_dim
        return torch.clamp(kl, min=free_nats).mean()

    dyn_loss = _kl(post_l.detach(), prior_l)
    rep_loss = _kl(post_l, prior_l.detach())
    total_kl = dyn_scale * dyn_loss + rep_scale * rep_loss
    return total_kl, dyn_loss, rep_loss


class VisualDecoder(nn.Module):
    """Lightweight transposed-CNN decoder reconstructing `(B, T, H, W, C)` images in `[0, 1]`."""

    def __init__(self, feat_dim: int, obs_shape: Tuple[int, int, int] = (64, 64, 3)):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.fc = nn.Linear(feat_dim, 256 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, self.obs_shape[-1], kernel_size=4, stride=2, padding=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        is_seq = feat.ndim == 3
        if is_seq:
            b, t, d = feat.shape
            x = feat.reshape(b * t, d)
        else:
            b, t = feat.shape[0], 1
            x = feat

        h = self.fc(x).reshape(-1, 256, 4, 4)
        img = torch.sigmoid(self.deconv(h))
        if img.shape[2] != self.obs_shape[0] or img.shape[3] != self.obs_shape[1]:
            img = F.interpolate(img, size=self.obs_shape[:2], mode="bilinear", align_corners=False)
        img = img.permute(0, 2, 3, 1).contiguous()
        if is_seq:
            return img.reshape(b, t, *self.obs_shape)
        return img


class ImaginationActorCritic(nn.Module):
    """
    Discrete Actor + SymLog Value Critic trained over latent imagination rollouts.
    Supports REINFORCE with slow value target and supervised Behavior Cloning.
    """

    def __init__(
        self,
        feat_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        gamma: float = 0.997,
        imag_lambda: float = 0.95,
        entropy_scale: float = 3e-4,
    ):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(gamma)
        self.imag_lambda = float(imag_lambda)
        self.entropy_scale = float(entropy_scale)

        self.actor = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            VSimBaBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            VSimBaBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
        self.slow_critic = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            VSimBaBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
        self.slow_critic.load_state_dict(self.critic.state_dict())
        for p in self.slow_critic.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_slow_critic(self, tau: float = 0.02) -> None:
        for p, sp in zip(self.critic.parameters(), self.slow_critic.parameters()):
            sp.data.lerp_(p.data, tau)

    def actor_dist(self, feat: torch.Tensor) -> Categorical:
        logits = unimix_logits(self.actor(feat), unimix_ratio=0.01)
        return Categorical(logits=logits)

    def value_symlog(self, feat: torch.Tensor) -> torch.Tensor:
        return self.critic(feat).squeeze(-1)

    def compute_lambda_returns(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        continues: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute TD(lambda) returns over imagined trajectories `(H, N)`.
        `rewards`, `continues`: `(H - 1, N)`; `values`: `(H, N)` in real scale.
        """
        h_minus_1 = rewards.shape[0]
        returns = torch.zeros_like(rewards)
        next_ret = values[-1]
        for t in reversed(range(h_minus_1)):
            disc = self.gamma * continues[t]
            next_ret = rewards[t] + disc * ((1.0 - self.imag_lambda) * values[t + 1] + self.imag_lambda * next_ret)
            returns[t] = next_ret
        return returns

    def compute_losses(
        self,
        imag_feats: torch.Tensor,
        imag_actions: torch.Tensor,
        imag_rewards: torch.Tensor,
        imag_continues: torch.Tensor,
        freeze_actor: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """
        Compute actor and critic losses over imagined rollouts of shape `(H, N, ...)`.
        """
        with torch.no_grad():
            slow_vals = symexp(self.slow_critic(imag_feats).squeeze(-1))
            returns = self.compute_lambda_returns(imag_rewards, slow_vals, imag_continues)
            weights = torch.cumprod(
                torch.cat([torch.ones_like(imag_continues[:1]), self.gamma * imag_continues[:-1]], dim=0),
                dim=0,
            )

        feat_in = imag_feats[:-1].detach()
        pred_val_symlog = self.value_symlog(feat_in)
        target_symlog = symlog(returns.detach())
        critic_loss = (weights * F.mse_loss(pred_val_symlog, target_symlog, reduction="none")).mean()

        if freeze_actor:
            actor_loss = torch.zeros((), device=imag_feats.device)
            ent_val = 0.0
        else:
            dist = self.actor_dist(feat_in)
            log_prob = dist.log_prob(imag_actions[:-1].detach())
            entropy = dist.entropy()
            adv = (returns - slow_vals[:-1]).detach()
            adv_scale = torch.clamp(adv.std(), min=1.0)
            norm_adv = adv / adv_scale
            actor_loss = -(weights * (log_prob * norm_adv + self.entropy_scale * entropy)).mean()
            ent_val = float(entropy.mean().item())

        metrics = {
            "actor_loss": float(actor_loss.detach().item()),
            "value_loss": float(critic_loss.detach().item()),
            "actor_entropy": ent_val,
            "imag_return_mean": float(returns.mean().item()),
        }
        return actor_loss, critic_loss, metrics
