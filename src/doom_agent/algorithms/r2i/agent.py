"""R2I Agent: SSM World Model + Latent Imagination Actor-Critic + Supervised BC."""

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from doom_agent.algorithms.r2i.world_model import R2IWorldModel
from doom_agent.algorithms.world_models.common import ImaginationActorCritic


class R2IAgent:
    """Recall-to-Imagine agent exposing the unified Dreamer-compatible training interface."""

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
        self.grad_clip = float(self.config.get("grad_clip", 100.0))

        self.wm = R2IWorldModel(
            obs_shape=self.obs_shape,
            action_dim=self.action_dim,
            d_model=int(self.config.get("d_model", 256)),
            ssm_layers=int(self.config.get("ssm_layers", 2)),
            ssm_state_dim=int(self.config.get("ssm_state_dim", 16)),
            stoch_dim=int(self.config.get("stoch_dim", 16)),
            discrete_classes=int(self.config.get("discrete_classes", 16)),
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
                is_first_t = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
            elif isinstance(is_first, bool):
                is_first_t = torch.full((n_envs,), float(is_first), dtype=torch.float32, device=self.device)
            else:
                is_first_t = torch.as_tensor(is_first, dtype=torch.float32, device=self.device)

            vec_t = None
            if self.vector_dim > 0 and vector is not None:
                vec_arr = np.asarray(vector, dtype=np.float32)
                if vec_arr.ndim == 1:
                    vec_arr = vec_arr[None, ...]
                vec_t = torch.as_tensor(vec_arr, dtype=torch.float32, device=self.device)

            slot = self.eval_state if eval_mode else self.train_state
            if slot is not None and slot[0]["deter"].shape[0] != n_envs:
                slot = None
            prev_state, prev_action_oh = slot if slot is not None else (None, None)

            embed = self.wm.encoder(obs_t, vector=vec_t)
            post, _ = self.wm.obs_step(prev_state, prev_action_oh, embed, is_first_t, deterministic=eval_mode)
            feat = self.wm.get_feat(post)
            dist = self.behavior.actor_dist(feat)
            action = torch.argmax(dist.logits, dim=-1) if eval_mode else dist.sample()
            action_oh = F.one_hot(action, self.action_dim).float()

            detached_state = {
                "deter": post["deter"].detach(),
                "stoch": post["stoch"].detach(),
                "ssm_states": [s.detach() for s in post["ssm_states"]],
            }
            if eval_mode:
                self.eval_state = (detached_state, action_oh.detach())
            else:
                self.train_state = (detached_state, action_oh.detach())

            act_np = action.cpu().numpy()
            return int(act_np[0]) if single else act_np
        finally:
            if eval_mode and was_training:
                self.wm.train()
                self.behavior.train()

    def _imagine_rollout(self, start_state: dict):
        state = start_state
        feats, actions, rewards, continues = [], [], [], []
        for _ in range(self.imag_horizon):
            feat = self.wm.get_feat(state)
            dist = self.behavior.actor_dist(feat)
            action = dist.sample()
            action_oh = F.one_hot(action, self.action_dim).float()
            feats.append(feat)
            actions.append(action)
            state = self.wm.img_step(state, action_oh)

        imag_feats = torch.stack(feats, dim=0)
        imag_actions = torch.stack(actions, dim=0)
        with torch.no_grad():
            rew, cont = self.wm.predict_reward_and_continue(imag_feats[1:])
        return imag_feats, imag_actions, rew, cont

    def train_step(self, batch: dict, freeze_actor: bool = False) -> Dict[str, float]:
        self.wm.train()
        self.behavior.train()
        data = self._to_device_batch(batch)

        # 1. Update SSM World Model
        wm_loss, _, step_states, metrics = self.wm.compute_loss(data)
        self.wm_opt.zero_grad()
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.wm.parameters(), self.grad_clip)
        self.wm_opt.step()

        # 2. Latent imagination from final posterior states of batch
        start_state = step_states[-1]
        self.behavior.update_slow_critic()
        imag_feats, imag_actions, imag_rewards, imag_continues = self._imagine_rollout(start_state)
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
        """Supervised Behavior Cloning step updating SSM World Model + Actor."""
        self.wm.train()
        self.behavior.train()
        data = self._to_device_batch(batch)

        wm_loss, post_seq, _, metrics = self.wm.compute_loss(data)
        self.wm_opt.zero_grad()
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.wm.parameters(), self.grad_clip)
        self.wm_opt.step()

        feats = self.wm.get_feat(post_seq).detach()
        dist = self.behavior.actor_dist(feats)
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
