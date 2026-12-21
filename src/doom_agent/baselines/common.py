"""Shared BaseAgent adapter base class for native PyTorch doom_agent algorithms (DRY)."""

from pathlib import Path
from typing import Optional, Type

import cv2
import numpy as np
import torch

from doom_agent.common.actions import COMBAT_ACTION_VECTORS, UNIVERSAL_ACTION_VECTORS


class NativePolicyAdapter:
    """
    Wraps any native doom_agent PyTorch agent (`MambaPPOAgent`, `PQNAgent`,
    `R2IAgent`, `TWISTERAgent`, `EfficientZeroV2Agent`) behind `BaseAgent`.
    """

    def __init__(
        self,
        agent_cls: Type,
        checkpoint_path: str,
        device: Optional[str] = None,
    ):
        if not checkpoint_path:
            raise ValueError(f"{self.__class__.__name__} requires a valid checkpoint_path.")

        resolved = Path(checkpoint_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Checkpoint not found at '{resolved}'.")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
        saved_cfg = dict(ckpt.get("config", {})) if isinstance(ckpt, dict) else {}
        saved_cfg["device"] = self.device

        self.obs_shape = tuple(saved_cfg.get("obs_shape", (64, 64, 3)))
        action_dim = int(saved_cfg.get("action_dim", len(UNIVERSAL_ACTION_VECTORS)))
        self._action_vectors = (
            COMBAT_ACTION_VECTORS
            if action_dim == len(COMBAT_ACTION_VECTORS)
            else UNIVERSAL_ACTION_VECTORS
        )
        self.use_vector = bool(saved_cfg.get("use_vector_obs", False))
        self.vector_dim = int(saved_cfg.get("vector_dim", 5)) if self.use_vector else 0

        self.agent = agent_cls(saved_cfg)
        self.agent.load(str(resolved))
        self._is_first = True

    def _preprocess_obs(self, obs: np.ndarray) -> np.ndarray:
        target_h, target_w, target_c = self.obs_shape
        frame = obs
        if target_c == 1 and frame.ndim == 3 and frame.shape[-1] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)[..., None]
        if frame.shape[0] != target_h or frame.shape[1] != target_w:
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            if frame.ndim == 2:
                frame = frame[..., None]
        return frame.astype(np.uint8)

    def _build_vector(self, health: float, ammo: float, frags: float) -> Optional[np.ndarray]:
        if not self.use_vector or self.vector_dim <= 0:
            return None
        vec = np.zeros(self.vector_dim, dtype=np.float32)
        if self.vector_dim >= 1:
            vec[0] = np.clip(health / 100.0, 0.0, 2.0)
        if self.vector_dim >= 2:
            vec[1] = np.clip(ammo / 100.0, 0.0, 3.0)
        if self.vector_dim >= 5:
            vec[4] = np.clip(frags, 0.0, 5.0)
        return vec

    def select_action(self, obs, health=100, ammo=50, frags=0):
        preproc = self._preprocess_obs(obs)
        vec = self._build_vector(health, ammo, frags)
        action_idx = int(
            self.agent.select_action(
                preproc, eval_mode=True, is_first=self._is_first, vector=vec
            )
        )
        self._is_first = False
        if 0 <= action_idx < len(self._action_vectors):
            return list(self._action_vectors[action_idx])
        return [0] * 7

    def reset(self):
        self.agent.reset_state(eval_mode=True)
        self._is_first = True
