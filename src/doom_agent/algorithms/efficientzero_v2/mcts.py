"""Latent Monte Carlo Tree Search (PUCT + MinMax normalization + Dirichlet noise)."""

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from doom_agent.algorithms.world_models.common import symexp


class _MinMaxStats:
    """Tracks min/max Q-values observed inside a search tree for PUCT scaling."""

    def __init__(self):
        self.minimum = float("inf")
        self.maximum = -float("inf")

    def update(self, value: float) -> None:
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def normalize(self, value: float) -> float:
        if self.maximum > self.minimum:
            return (value - self.minimum) / (self.maximum - self.minimum)
        return value


class _MCTSNode:
    """Single node in the latent search tree."""

    __slots__ = ("prior", "visit_count", "value_sum", "reward", "latent", "children")

    def __init__(self, prior: float):
        self.prior = float(prior)
        self.visit_count = 0
        self.value_sum = 0.0
        self.reward = 0.0
        self.latent: Optional[torch.Tensor] = None
        self.children: Dict[int, "_MCTSNode"] = {}

    @property
    def expanded(self) -> bool:
        return len(self.children) > 0

    @property
    def value(self) -> float:
        return 0.0 if self.visit_count == 0 else self.value_sum / self.visit_count

    def expand(self, latent: torch.Tensor, policy_probs: np.ndarray, reward: float = 0.0) -> None:
        self.latent = latent
        self.reward = float(reward)
        for action_idx, prob in enumerate(policy_probs):
            self.children[action_idx] = _MCTSNode(prior=float(prob))


class LatentMCTS:
    """Deliberative PUCT tree search operating purely over learned latent dynamics."""

    def __init__(
        self,
        num_simulations: int = 16,
        discount: float = 0.99,
        pb_c_base: float = 19652.0,
        pb_c_init: float = 1.25,
        dirichlet_alpha: float = 0.3,
        dirichlet_frac: float = 0.25,
    ):
        self.num_simulations = max(1, int(num_simulations))
        self.discount = float(discount)
        self.pb_c_base = float(pb_c_base)
        self.pb_c_init = float(pb_c_init)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_frac = float(dirichlet_frac)

    def _ucb_score(self, parent: _MCTSNode, child: _MCTSNode, stats: _MinMaxStats) -> float:
        pb_c = math.log((parent.visit_count + self.pb_c_base + 1.0) / self.pb_c_base) + self.pb_c_init
        pb_c *= math.sqrt(parent.visit_count) / (child.visit_count + 1.0)
        prior_score = pb_c * child.prior
        if child.visit_count > 0:
            value_score = stats.normalize(child.reward + self.discount * child.value)
        else:
            value_score = 0.0
        return prior_score + value_score

    def _select_child(self, node: _MCTSNode, stats: _MinMaxStats) -> Tuple[int, _MCTSNode]:
        best_action, best_child = -1, None
        best_score = -float("inf")
        for action_idx, child in node.children.items():
            score = self._ucb_score(node, child, stats)
            if score > best_score:
                best_score = score
                best_action = action_idx
                best_child = child
        return best_action, best_child

    def _backpropagate(self, search_path, value: float, stats: _MinMaxStats) -> None:
        running_val = float(value)
        for node in reversed(search_path):
            node.value_sum += running_val
            node.visit_count += 1
            stats.update(node.value)
            running_val = node.reward + self.discount * running_val

    @torch.no_grad()
    def run(
        self,
        network,
        root_latent: torch.Tensor,
        add_exploration_noise: bool = True,
        temperature: float = 1.0,
    ) -> Tuple[int, np.ndarray, float]:
        """
        Execute `num_simulations` latent rollouts from a single `root_latent (1, D)`.
        Returns `(selected_action, visit_policy_probs, root_value)`.
        """
        device = root_latent.device
        stats = _MinMaxStats()

        logits, root_val_sym = network.predict(root_latent)
        root_probs = F.softmax(logits[0], dim=-1).cpu().numpy()
        root_value = float(symexp(root_val_sym[0]).item())

        if add_exploration_noise:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(root_probs))
            root_probs = (1.0 - self.dirichlet_frac) * root_probs + self.dirichlet_frac * noise

        root = _MCTSNode(prior=0.0)
        root.expand(root_latent, root_probs, reward=0.0)
        root.visit_count = 1
        root.value_sum = root_value
        stats.update(root_value)

        for _ in range(self.num_simulations):
            node = root
            search_path = [node]
            last_action = 0

            while node.expanded:
                last_action, node = self._select_child(node, stats)
                search_path.append(node)

            parent = search_path[-2]
            act_tensor = torch.tensor([last_action], dtype=torch.long, device=device)
            next_latent, rew_sym = network.dynamics(parent.latent, act_tensor)
            child_logits, child_val_sym = network.predict(next_latent)

            child_probs = F.softmax(child_logits[0], dim=-1).cpu().numpy()
            child_reward = float(symexp(rew_sym[0]).item())
            child_value = float(symexp(child_val_sym[0]).item())

            node.expand(next_latent, child_probs, reward=child_reward)
            self._backpropagate(search_path, child_value, stats)

        visits = np.array([root.children[a].visit_count for a in range(len(root_probs))], dtype=np.float32)
        visit_probs = visits / max(visits.sum(), 1.0)

        if temperature <= 1e-3:
            action = int(np.argmax(visits))
        else:
            scaled = np.power(visits, 1.0 / temperature)
            scaled_probs = scaled / max(scaled.sum(), 1e-8)
            action = int(np.random.choice(len(visits), p=scaled_probs))

        return action, visit_probs, float(root.value)
