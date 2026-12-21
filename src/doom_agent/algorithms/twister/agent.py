"""TWISTER Agent: Causal Transformer + AC-CPC World Model + Imagination Actor-Critic."""

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from doom_agent.algorithms.twister.world_model import TWISTERWorldModel
from doom_agent.algorithms.world_models.common import (
    ImaginationActorCritic,
    sample_straight_through_categorical,
)


class TWISTERAgent:
    """TWISTER agent exposing the unified Dreamer-compatible training & BC interface."""

    def __init__(self, config: dict, run_dir=None):
        self.config = dict(config)
        self.device = torch.device(self.config.get("device", "cpu"))
        self.obs_shape = tuple(self.config.get("obs_shape", (64, 64, 3)))
        self.action_dim = int(self.config.get("action_dim", 12))
        self.vector_dim = (
            int(self.config.get("vector_dim", 5))
            if self.config.get("use_vector_obs", False)
            else 0
        )
        self.imag_horizon = int(self.config.get("imag_horizon", 15))
        self.context_window = int(self.config.get("context_window", 16))
        self.grad_clip = float(self.config.get("grad_clip", 100.0))

        self.wm = TWISTERWorldModel(
            obs_shape=self.obs_shape,
            action_dim=self.action_dim,
            d_model=int(self.config.get("d_model", 256)),
            n_heads=int(self.config.get("n_heads", 4)),
            n_layers=int(self.config.get("n_layers", 3)),
            max_context=int(self.config.get("max_context", 64)),
            stoch_dim=int(self.config.get("stoch_dim", 16)),
            discrete_classes=int(self.config.get("discrete_classes", 16)),
            cpc_horizon=int(self.config.get("cpc_horizon", 6)),
            cpc_scale=float(self.config.get("cpc_scale", 0.5)),
            vector_dim=self.vector_dim,
        ).to(self.device)

        self.behavior = ImaginationActorCritic(
            feat_dim=self.wm.feat_dim,
            action_dim=self.action_dim,
            hidden_dim=int(self.config.get("units", 256)),
            gamma=float(self.config.get("discount", 0.997)),
            imag_lambda=float(self.config.get("discount_lambda", 0.95)),
            entropy_scale=float(self.config.get("actor_entropy", 3e-4)),
        ).to(self.device)

        self.wm_opt = torch.optim.AdamW(self.wm.parameters(), lr=float(self.config.get("model_lr", 1e-4)))
        self.actor_opt = torch.optim.AdamW(
            self.behavior.actor.parameters(), lr=float(self.config.get("actor_lr", 3e-5))
        )
        self.critic_opt = torch.optim.AdamW(
            self.behavior.critic.parameters(), lr=float(self.config.get("critic_lr", 3e-5))
        )

        # Rolling token histories isolated for train vs eval: (token_history (N, L, D), last_stoch (N, S), last_act (N, A))
        self.train_state = None
        self.eval_state = None

    def reset_state(self, eval_mode: Optional[bool] = None) -> None:
        if eval_mode is None:
            self.train_state = None
            self.eval_state = None
        elif eval_mode:
            self.eval_state = None
        else:
            self.train_state = None

    def _to_device_batch(self, batch: dict) -> Dict[str, torch.Tensor]:
        out = {
            "obs": batch["obs"].to(dtype=torch.uint8, device=self.device),
            "action": batch["action"].long().to(self.device),
            "reward": batch["reward"].float().to(self.device),
            "done": batch["done"].float().to(self.device),
            "is_first": batch["is_first"].float().to(self.device),
        }
        if self.vector_dim > 0 and "vector" in batch:
            out["vector"] = batch["vector"].float().to(self.device)
        return out

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, eval_mode: bool = False, deterministic=None, is_first=None, vector=None):
        if deterministic is not None:
            eval_mode = deterministic

        was_training = self.wm.training
        self.wm.train(not eval_mode)
        self.behavior.train(not eval_mode)
        try:
            single = obs.ndim == 3
            obs_batch = obs[None, ...] if single else obs
            n_envs = obs_batch.shape[0]
            obs_t = torch.as_tensor(obs_batch, device=self.device)

            if is_first is None:
                reset_t = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
            elif isinstance(is_first, bool):
                reset_t = torch.full((n_envs,), float(is_first), dtype=torch.float32, device=self.device)
            else:
                reset_t = torch.as_tensor(is_first, dtype=torch.float32, device=self.device)

            vec_t = None
            if self.vector_dim > 0 and vector is not None:
                vec_arr = np.asarray(vector, dtype=np.float32)
                if vec_arr.ndim == 1:
                    vec_arr = vec_arr[None, ...]
                vec_t = torch.as_tensor(vec_arr, dtype=torch.float32, device=self.device)

            slot = self.eval_state if eval_mode else self.train_state
            if slot is None or slot[0].shape[0] != n_envs:
                history = torch.zeros((n_envs, 0, self.wm.d_model), device=self.device)
                prev_stoch = torch.zeros((n_envs, self.wm.stoch_flat_dim), device=self.device)
                prev_act = torch.zeros((n_envs, self.action_dim), device=self.device)
            else:
                history, prev_stoch, prev_act = slot

            mask = (1.0 - reset_t).unsqueeze(-1)
            prev_stoch = prev_stoch * mask
            prev_act = prev_act * mask
            if history.shape[1] > 0:
                history = history * mask.unsqueeze(1)

            new_tok = self.wm.token_proj(torch.cat([prev_stoch, prev_act], dim=-1)).unsqueeze(1)
            history = torch.cat([history, new_tok], dim=1)[:, -self.context_window :]
            hidden = self.wm.run_transformer(history)[:, -1]

            _, post_stoch, _ = self.wm.encode_posterior(obs_t, vector=vec_t, deterministic=eval_mode)
            stoch_flat = post_stoch.reshape(n_envs, self.wm.stoch_flat_dim)
            feat = torch.cat([hidden, stoch_flat], dim=-1)

            dist = self.behavior.actor_dist(feat)
            action = torch.argmax(dist.logits, dim=-1) if eval_mode else dist.sample()
            action_oh = F.one_hot(action, self.action_dim).float()

            next_slot = (history.detach(), stoch_flat.detach(), action_oh.detach())
            if eval_mode:
                self.eval_state = next_slot
            else:
                self.train_state = next_slot

            act_np = action.cpu().numpy()
            return int(act_np[0]) if single else act_np
        finally:
            if eval_mode and was_training:
                self.wm.train()
                self.behavior.train()

    def _imagine_rollout(self, seed_tokens: torch.Tensor, start_stoch: torch.Tensor):
        """Autoregressive latent imagination using the causal Transformer."""
        history = seed_tokens[:, -self.context_window :]
        stoch = start_stoch
        feats, actions = [], []

        for _ in range(self.imag_horizon):
            hidden = self.wm.run_transformer(history)[:, -1]
            feat = torch.cat([hidden, stoch], dim=-1)
            dist = self.behavior.actor_dist(feat)
            action = dist.sample()
            action_oh = F.one_hot(action, self.action_dim).float()
            feats.append(feat)
            actions.append(action)

            next_tok = self.wm.token_proj(torch.cat([stoch, action_oh], dim=-1)).unsqueeze(1)
            history = torch.cat([history, next_tok], dim=1)[:, -self.context_window :]
            next_hidden = self.wm.run_transformer(history)[:, -1]
            prior_logits = self.wm.prior_head(next_hidden).reshape(
                -1, self.wm.stoch_dim, self.wm.discrete_classes
            )
            stoch = sample_straight_through_categorical(prior_logits).reshape(
                -1, self.wm.stoch_flat_dim
            )

        imag_feats = torch.stack(feats, dim=0)
        imag_actions = torch.stack(actions, dim=0)
        with torch.no_grad():
            rew, cont = self.wm.predict_reward_and_continue(imag_feats[1:])
        return imag_feats, imag_actions, rew, cont

    def train_step(self, batch: dict, freeze_actor: bool = False) -> Dict[str, float]:
        self.wm.train()
        self.behavior.train()
        data = self._to_device_batch(batch)

        wm_loss, _, tokens, stoch_seq, metrics = self.wm.compute_loss(data)
        self.wm_opt.zero_grad()
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.wm.parameters(), self.grad_clip)
        self.wm_opt.step()

        self.behavior.update_slow_critic()
        imag_feats, imag_actions, imag_rewards, imag_continues = self._imagine_rollout(
            tokens, stoch_seq[:, -1]
        )
        actor_loss, critic_loss, beh_metrics = self.behavior.compute_losses(
            imag_feats, imag_actions, imag_rewards, imag_continues, freeze_actor=freeze_actor
        )

        if not freeze_actor:
            self.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.behavior.actor.parameters(), self.grad_clip)
            self.actor_opt.step()

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.behavior.critic.parameters(), self.grad_clip)
        self.critic_opt.step()

        metrics.update(beh_metrics)
        return metrics

    def train_critic_warmup_step(self, batch: dict) -> Dict[str, float]:
        metrics = self.train_step(batch, freeze_actor=True)
        metrics["critic_warmup"] = 1.0
        return metrics

    def train_bc_step(self, batch: dict) -> Dict[str, float]:
        self.wm.train()
        self.behavior.train()
        data = self._to_device_batch(batch)

        wm_loss, feats, _, _, metrics = self.wm.compute_loss(data)
        self.wm_opt.zero_grad()
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.wm.parameters(), self.grad_clip)
        self.wm_opt.step()

        dist = self.behavior.actor_dist(feats.detach())
        bc_loss = -dist.log_prob(data["action"]).mean()

        self.actor_opt.zero_grad()
        bc_loss.backward()
        nn.utils.clip_grad_norm_(self.behavior.actor.parameters(), self.grad_clip)
        self.actor_opt.step()

        with torch.no_grad():
            acc = (torch.argmax(dist.logits, dim=-1) == data["action"]).float().mean().item()

        metrics["bc_loss"] = float(bc_loss.detach().item())
        metrics["bc_accuracy"] = acc
        metrics["total_loss"] = metrics["model_loss"] + metrics["bc_loss"]
        return metrics

    def save(self, path: str) -> None:
        torch.save(
            {
                "config": self.config,
                "wm_state_dict": self.wm.state_dict(),
                "behavior_state_dict": self.behavior.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.wm.load_state_dict(ckpt["wm_state_dict"], strict=False)
        self.behavior.load_state_dict(ckpt["behavior_state_dict"], strict=False)
