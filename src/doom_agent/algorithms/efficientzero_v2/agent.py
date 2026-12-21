"""EfficientZero V2 Agent: Latent MCTS planning + K-step unrolled dynamics & consistency training."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from doom_agent.algorithms.efficientzero_v2.mcts import LatentMCTS
from doom_agent.algorithms.efficientzero_v2.network import EfficientZeroV2Network
from doom_agent.algorithms.world_models.common import symexp, symlog


class EfficientZeroV2Agent:
    """Model-based MCTS planning agent supporting discrete ViZDoom control."""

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

        self.unroll_steps = int(self.config.get("unroll_steps", 5))
        self.td_steps = int(self.config.get("td_steps", 5))
        self.discount = float(self.config.get("discount", 0.99))
        self.consistency_coef = float(self.config.get("consistency_coef", 2.0))
        self.value_coef = float(self.config.get("value_coef", 0.25))
        self.reward_coef = float(self.config.get("reward_coef", 1.0))
        self.policy_coef = float(self.config.get("policy_coef", 1.0))
        self.grad_clip = float(self.config.get("grad_clip", 10.0))

        self.network = EfficientZeroV2Network(
            obs_shape=self.obs_shape,
            action_dim=self.action_dim,
            latent_dim=int(self.config.get("latent_dim", 256)),
            vector_dim=self.vector_dim,
            simba_blocks=int(self.config.get("simba_blocks", 2)),
        ).to(self.device)

        self.mcts = LatentMCTS(
            num_simulations=int(self.config.get("num_simulations", 16)),
            discount=self.discount,
            dirichlet_alpha=float(self.config.get("dirichlet_alpha", 0.3)),
            dirichlet_frac=float(self.config.get("dirichlet_frac", 0.25)),
        )

        self.optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=float(self.config.get("lr", 3e-4)),
            weight_decay=float(self.config.get("weight_decay", 1e-4)),
        )

    def reset_state(self, eval_mode: Optional[bool] = None) -> None:
        """Stateless per-step latent root representation (interface compatibility)."""
        return None

    @torch.no_grad()
    def plan(
        self,
        obs: np.ndarray,
        eval_mode: bool = False,
        vector: Optional[np.ndarray] = None,
    ) -> Tuple[int, np.ndarray, float]:
        """Run Latent MCTS on a single observation `(H, W, C)`."""
        was_training = self.network.training
        self.network.eval()
        try:
            obs_t = torch.as_tensor(obs[None, ...], device=self.device)
            vec_t = None
            if self.vector_dim > 0 and vector is not None:
                vec_t = torch.as_tensor(np.asarray(vector, dtype=np.float32)[None, ...], device=self.device)
            root_latent = self.network.represent(obs_t, vector=vec_t)
            return self.mcts.run(
                self.network,
                root_latent,
                add_exploration_noise=not eval_mode,
                temperature=0.0 if eval_mode else 1.0,
            )
        finally:
            if was_training:
                self.network.train()

    def select_action(self, obs: np.ndarray, eval_mode: bool = False, is_first=None, vector=None):
        """Select action(s) via Latent MCTS for single `(H, W, C)` or batched `(N, H, W, C)` obs."""
        if obs.ndim == 3:
            action, _, _ = self.plan(obs, eval_mode=eval_mode, vector=vector)
            return action
        actions = []
        for i in range(obs.shape[0]):
            vec_i = vector[i] if vector is not None else None
            act, _, _ = self.plan(obs[i], eval_mode=eval_mode, vector=vec_i)
            actions.append(act)
        return np.array(actions, dtype=np.int64)

    def _compute_n_step_value_targets(
        self,
        obs: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        vectors: Optional[torch.Tensor],
        k_steps: int,
    ) -> torch.Tensor:
        """Compute n-step bootstrapped returns for `k = 0..k_steps`."""
        b, t = rewards.shape
        with torch.no_grad():
            enc_all = self.network.represent(obs, vector=vectors)
            _, vals_sym = self.network.predict(enc_all)
            vals = symexp(vals_sym)  # (B, T)

        targets = torch.zeros((b, k_steps + 1), dtype=torch.float32, device=self.device)
        for k in range(k_steps + 1):
            ret = torch.zeros(b, dtype=torch.float32, device=self.device)
            disc = torch.ones(b, dtype=torch.float32, device=self.device)
            end_idx = min(k + self.td_steps, t)
            for j in range(k, end_idx):
                ret = ret + disc * rewards[:, j]
                disc = disc * self.discount * (1.0 - dones[:, j].float())
            if end_idx < t:
                ret = ret + disc * vals[:, end_idx]
            targets[:, k] = ret
        return targets

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Unroll latent dynamics for `K` steps and optimize:
        policy loss + symlog value loss + symlog reward loss + SimSiam consistency loss.
        """
        self.network.train()
        obs = batch["obs"].to(dtype=torch.uint8, device=self.device)
        actions = batch["action"].long().to(self.device)
        rewards = batch["reward"].float().to(self.device)
        dones = batch["done"].float().to(self.device)
        vectors = batch["vector"].float().to(self.device) if (self.vector_dim > 0 and "vector" in batch) else None
        mcts_policies = batch["mcts_policy"].float().to(self.device) if "mcts_policy" in batch else None

        seq_len = actions.shape[1]
        k_steps = min(self.unroll_steps, seq_len - 1)
        if k_steps < 1:
            raise ValueError(f"EfficientZeroV2 requires sequence length >= 2, got {seq_len}")

        value_targets = self._compute_n_step_value_targets(obs, rewards, dones, vectors, k_steps)

        # Initial root representation
        vec_0 = vectors[:, 0] if vectors is not None else None
        latent = self.network.represent(obs[:, 0], vector=vec_0)
        policy_logits, val_sym = self.network.predict(latent)

        value_loss = F.mse_loss(val_sym, symlog(value_targets[:, 0]))
        if mcts_policies is not None:
            policy_loss = -(mcts_policies[:, 0] * F.log_softmax(policy_logits, dim=-1)).sum(dim=-1).mean()
        else:
            policy_loss = F.cross_entropy(policy_logits, actions[:, 0])

        reward_loss = torch.zeros((), device=self.device)
        consistency_loss = torch.zeros((), device=self.device)
        scale = 1.0 / k_steps

        for k in range(k_steps):
            next_latent, pred_rew_sym = self.network.dynamics(latent, actions[:, k])
            next_logits, next_val_sym = self.network.predict(next_latent)

            reward_loss = reward_loss + scale * F.mse_loss(pred_rew_sym, symlog(rewards[:, k]))
            value_loss = value_loss + scale * F.mse_loss(next_val_sym, symlog(value_targets[:, k + 1]))

            if mcts_policies is not None:
                p_loss = -(mcts_policies[:, k + 1] * F.log_softmax(next_logits, dim=-1)).sum(dim=-1).mean()
            else:
                p_loss = F.cross_entropy(next_logits, actions[:, k + 1])
            policy_loss = policy_loss + scale * p_loss

            with torch.no_grad():
                vec_next = vectors[:, k + 1] if vectors is not None else None
                target_latent = self.network.represent(obs[:, k + 1], vector=vec_next)
            consistency_loss = consistency_loss + scale * self.network.consistency_loss(
                next_latent, target_latent
            )

            # Scale gradient along dynamics unroll as in MuZero / EfficientZero
            latent = next_latent * 0.5 + next_latent.detach() * 0.5

        total_loss = (
            self.policy_coef * policy_loss
            + self.value_coef * value_loss
            + self.reward_coef * reward_loss
            + self.consistency_coef * consistency_loss
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.grad_clip)
        self.optimizer.step()

        return {
            "total_loss": float(total_loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "reward_loss": float(reward_loss.detach().item()),
            "consistency_loss": float(consistency_loss.detach().item()),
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
