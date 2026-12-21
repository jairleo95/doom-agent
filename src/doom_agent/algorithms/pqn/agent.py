"""PQN (Parallelized Q-Network) Agent with online Q(lambda) returns and no target network."""

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from doom_agent.algorithms.pqn.network import PQNNetwork


def compute_q_lambda_targets(
    rewards: torch.Tensor,
    max_q_values: torch.Tensor,
    dones: torch.Tensor,
    next_max_q: torch.Tensor,
    gamma: float = 0.99,
    td_lambda: float = 0.65,
) -> torch.Tensor:
    """
    Compute vectorized PQN Q(lambda) targets over `(B, T)` parallel trajectories
    without a target network or replay buffer.
    """
    b, t = rewards.shape
    targets = torch.zeros((b, t), dtype=torch.float32, device=rewards.device)
    lambda_return = next_max_q

    for step_idx in reversed(range(t)):
        non_terminal = 1.0 - dones[:, step_idx].float()
        if step_idx == t - 1:
            next_v = next_max_q
            lambda_return = rewards[:, step_idx] + gamma * non_terminal * next_v
        else:
            next_v = max_q_values[:, step_idx + 1]
            bootstrap = (1.0 - td_lambda) * next_v + td_lambda * lambda_return
            lambda_return = rewards[:, step_idx] + gamma * non_terminal * bootstrap
        targets[:, step_idx] = lambda_return

    return targets


class PQNAgent:
    """Parallelized Q-Network agent stabilized with LayerNorm + V-SimBa."""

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
        self.td_lambda = float(self.config.get("td_lambda", 0.65))
        self.eps_start = float(self.config.get("eps_start", 1.0))
        self.eps_end = float(self.config.get("eps_end", 0.05))
        self.eps_decay_steps = int(self.config.get("eps_decay_steps", 250_000))
        self.update_epochs = int(self.config.get("update_epochs", 4))
        self.minibatch_envs = int(self.config.get("minibatch_envs", 4))
        self.max_grad_norm = float(self.config.get("max_grad_norm", 10.0))
        self.steps_seen = 0

        self.network = PQNNetwork(
            obs_shape=self.obs_shape,
            action_dim=self.action_dim,
            embed_dim=int(self.config.get("embed_dim", 256)),
            vector_dim=self.vector_dim,
            simba_blocks=int(self.config.get("simba_blocks", 2)),
            use_gru=bool(self.config.get("use_gru", True)),
        ).to(self.device)

        self.optimizer = torch.optim.RAdam(
            self.network.parameters(),
            lr=float(self.config.get("lr", 2.5e-4)),
        )

        self.train_state: Optional[torch.Tensor] = None
        self.eval_state: Optional[torch.Tensor] = None

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.steps_seen / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def reset_state(self, eval_mode: Optional[bool] = None) -> None:
        if eval_mode is None:
            self.train_state = None
            self.eval_state = None
        elif eval_mode:
            self.eval_state = None
        else:
            self.train_state = None

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, eval_mode: bool = False, is_first=None, vector=None):
        was_training = self.network.training
        self.network.train(not eval_mode)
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

            state = self.eval_state if eval_mode else self.train_state
            if state is not None and state.shape[0] != n_envs:
                state = None

            q_vals, next_state = self.network.step(obs_t, state=state, reset=reset_t, vector=vec_t)
            detached_state = next_state.detach() if next_state is not None else None
            if eval_mode:
                self.eval_state = detached_state
            else:
                self.train_state = detached_state
                self.steps_seen += n_envs

            greedy = torch.argmax(q_vals, dim=-1).cpu().numpy()
            if not eval_mode:
                eps = self.epsilon
                explore_mask = np.random.random(n_envs) < eps
                random_acts = np.random.randint(0, self.action_dim, size=n_envs)
                actions = np.where(explore_mask, random_acts, greedy)
            else:
                actions = greedy

            return int(actions[0]) if single else actions
        finally:
            if eval_mode and was_training:
                self.network.train()

    def update(self, rollout: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Update Q-network online using PQN Q(lambda) targets over `(N, T, ...)`."""
        self.network.train()
        obs = rollout["obs"].to(self.device)
        actions = rollout["action"].long().to(self.device)
        rewards = rollout["reward"].float().to(self.device)
        dones = rollout["done"].float().to(self.device)
        is_firsts = rollout["is_first"].float().to(self.device)
        next_obs = rollout["next_obs"].to(self.device)
        vectors = rollout["vector"].float().to(self.device) if "vector" in rollout else None
        next_vec = rollout["next_vector"].float().to(self.device) if "next_vector" in rollout else None

        with torch.no_grad():
            q_all = self.network.forward_sequence(obs, is_firsts, vector_seq=vectors)
            max_q = q_all.max(dim=-1).values
            next_q_all, _ = self.network.step(next_obs, state=None, vector=next_vec)
            next_max_q = next_q_all.max(dim=-1).values
            targets = compute_q_lambda_targets(
                rewards, max_q, dones, next_max_q, self.gamma, self.td_lambda
            )

        n_envs = obs.shape[0]
        mb_size = max(1, min(self.minibatch_envs, n_envs))
        td_losses, q_means = [], []

        for _ in range(self.update_epochs):
            perm = torch.randperm(n_envs, device=self.device)
            for start in range(0, n_envs, mb_size):
                idx = perm[start : start + mb_size]
                mb_vec = vectors[idx] if vectors is not None else None
                q_pred_all = self.network.forward_sequence(obs[idx], is_firsts[idx], vector_seq=mb_vec)
                q_taken = q_pred_all.gather(-1, actions[idx].unsqueeze(-1)).squeeze(-1)

                loss = F.smooth_l1_loss(q_taken, targets[idx])
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                td_losses.append(float(loss.item()))
                q_means.append(float(q_taken.mean().item()))

        return {
            "td_loss": float(np.mean(td_losses)),
            "q_mean": float(np.mean(q_means)),
            "epsilon": float(self.epsilon),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "config": self.config,
                "steps_seen": self.steps_seen,
                "network_state_dict": self.network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state_dict = ckpt.get("network_state_dict", ckpt)
        self.network.load_state_dict(state_dict, strict=False)
        if isinstance(ckpt, dict):
            self.steps_seen = int(ckpt.get("steps_seen", 0))
            if "optimizer_state_dict" in ckpt:
                try:
                    self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                except Exception:
                    pass
