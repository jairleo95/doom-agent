"""Mamba-PPO Agent: GAE, clipped PPO updates, isolated eval state, and checkpointing."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from doom_agent.algorithms.mamba_ppo.network import MambaActorCritic


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute Generalized Advantage Estimation over `(B, T)` trajectories.
    Returns `(advantages, returns)` of shape `(B, T)`.
    """
    b, t = rewards.shape
    advantages = torch.zeros((b, t), dtype=torch.float32, device=rewards.device)
    last_gae = torch.zeros(b, dtype=torch.float32, device=rewards.device)
    next_val = next_value

    for step_idx in reversed(range(t)):
        non_terminal = 1.0 - dones[:, step_idx].float()
        delta = rewards[:, step_idx] + gamma * next_val * non_terminal - values[:, step_idx]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[:, step_idx] = last_gae
        next_val = values[:, step_idx]

    returns = advantages + values
    return advantages, returns


class MambaPPOAgent:
    """Proximal Policy Optimization agent with Mamba-style SSM memory and V-SimBa encoder."""

    def __init__(self, config: dict):
        self.config = dict(config)
        self.device = torch.device(self.config.get("device", "cpu"))
        self.obs_shape = tuple(self.config.get("obs_shape", (64, 64, 3)))
        self.action_dim = int(self.config.get("action_dim", 12))
        self.vector_dim = (
            int(self.config.get("vector_dim", 5))
            if self.config.get("use_vector_obs", False)
            else 0
        )

        self.gamma = float(self.config.get("gamma", 0.99))
        self.gae_lambda = float(self.config.get("gae_lambda", 0.95))
        self.clip_coef = float(self.config.get("clip_coef", 0.2))
        self.vf_coef = float(self.config.get("vf_coef", 0.5))
        self.ent_coef = float(self.config.get("ent_coef", 0.01))
        self.max_grad_norm = float(self.config.get("max_grad_norm", 0.5))
        self.update_epochs = int(self.config.get("update_epochs", 4))
        self.minibatch_envs = int(self.config.get("minibatch_envs", 4))

        self.network = MambaActorCritic(
            obs_shape=self.obs_shape,
            action_dim=self.action_dim,
            embed_dim=int(self.config.get("embed_dim", 256)),
            ssm_layers=int(self.config.get("ssm_layers", 2)),
            ssm_state_dim=int(self.config.get("ssm_state_dim", 16)),
            vector_dim=self.vector_dim,
            simba_blocks=int(self.config.get("simba_blocks", 2)),
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=float(self.config.get("lr", 2.5e-4)),
            eps=1e-5,
            weight_decay=float(self.config.get("weight_decay", 1e-4)),
        )

        self.train_state: Optional[List[torch.Tensor]] = None
        self.eval_state: Optional[List[torch.Tensor]] = None

    def _get_state(self, eval_mode: bool) -> Optional[List[torch.Tensor]]:
        return self.eval_state if eval_mode else self.train_state

    def _set_state(self, eval_mode: bool, state: Optional[List[torch.Tensor]]) -> None:
        if eval_mode:
            self.eval_state = state
        else:
            self.train_state = state

    def reset_state(self, eval_mode: Optional[bool] = None) -> None:
        if eval_mode is None:
            self.train_state = None
            self.eval_state = None
        elif eval_mode:
            self.eval_state = None
        else:
            self.train_state = None

    def _prepare_step_inputs(self, obs: np.ndarray, is_first, vector):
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
        return single, n_envs, obs_t, reset_t, vec_t

    @torch.no_grad()
    def act_and_value(
        self,
        obs: np.ndarray,
        eval_mode: bool = False,
        is_first=None,
        vector=None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(actions, log_probs, values)` for vectorized rollout collection."""
        was_training = self.network.training
        self.network.train(not eval_mode)
        try:
            single, n_envs, obs_t, reset_t, vec_t = self._prepare_step_inputs(obs, is_first, vector)
            state = self._get_state(eval_mode)
            if state is not None and state[0].shape[0] != n_envs:
                state = None

            dist, value, next_state = self.network.step(obs_t, states=state, reset=reset_t, vector=vec_t)
            self._set_state(eval_mode, [s.detach() for s in next_state])

            action = torch.argmax(dist.logits, dim=-1) if eval_mode else dist.sample()
            log_prob = dist.log_prob(action)

            act_np = action.cpu().numpy()
            lp_np = log_prob.cpu().numpy()
            val_np = value.cpu().numpy()
            if single:
                return int(act_np[0]), float(lp_np[0]), float(val_np[0])
            return act_np, lp_np, val_np
        finally:
            if eval_mode and was_training:
                self.network.train()

    def select_action(self, obs: np.ndarray, eval_mode: bool = False, is_first=None, vector=None):
        action, _, _ = self.act_and_value(obs, eval_mode=eval_mode, is_first=is_first, vector=vector)
        return action

    def update(self, rollout: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Perform clipped PPO updates over a collected rollout dictionary:
        - `obs`: (N, T, H, W, C) uint8
        - `action`: (N, T) long
        - `log_prob`: (N, T) float32
        - `reward`: (N, T) float32
        - `done`: (N, T) float32
        - `is_first`: (N, T) float32
        - `value`: (N, T) float32
        - `next_value`: (N,) float32
        - optional `vector`: (N, T, D) float32
        """
        self.network.train()
        obs = rollout["obs"].to(self.device)
        actions = rollout["action"].long().to(self.device)
        old_log_probs = rollout["log_prob"].float().to(self.device)
        rewards = rollout["reward"].float().to(self.device)
        dones = rollout["done"].float().to(self.device)
        is_firsts = rollout["is_first"].float().to(self.device)
        old_values = rollout["value"].float().to(self.device)
        next_value = rollout["next_value"].float().to(self.device)
        vectors = rollout["vector"].float().to(self.device) if "vector" in rollout else None

        advantages, returns = compute_gae(
            rewards, old_values, dones, next_value, self.gamma, self.gae_lambda
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n_envs = obs.shape[0]
        mb_size = max(1, min(self.minibatch_envs, n_envs))

        pg_losses, vf_losses, entropies, approx_kls = [], [], [], []
        for _ in range(self.update_epochs):
            perm = torch.randperm(n_envs, device=self.device)
            for start in range(0, n_envs, mb_size):
                idx = perm[start : start + mb_size]
                mb_vec = vectors[idx] if vectors is not None else None
                new_lp, ent, new_val = self.network.evaluate_sequences(
                    obs[idx], actions[idx], is_firsts[idx], vector_seq=mb_vec
                )

                log_ratio = new_lp - old_log_probs[idx]
                ratio = torch.exp(log_ratio)
                mb_adv = advantages[idx]

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_clipped = old_values[idx] + torch.clamp(
                    new_val - old_values[idx], -self.clip_coef, self.clip_coef
                )
                vf_loss = 0.5 * torch.max(
                    (new_val - returns[idx]).pow(2), (v_clipped - returns[idx]).pow(2)
                ).mean()
                entropy_loss = ent.mean()

                loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * entropy_loss
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                entropies.append(float(entropy_loss.item()))
                approx_kls.append(float(approx_kl))

        return {
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(vf_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "config": self.config,
                "network_state_dict": self.network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state_dict = ckpt.get("network_state_dict", ckpt)
        self.network.load_state_dict(state_dict, strict=False)
        if isinstance(ckpt, dict) and "optimizer_state_dict" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass
