import sys
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

# Add project root and src to path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(root_dir / "src") not in sys.path:
    sys.path.append(str(root_dir / "src"))

from doom_agent.algorithms.dreamer.v3.agent import DreamerV3Agent
from doom_agent.common.actions import UNIVERSAL_ACTION_VECTORS


def _inspect_checkpoint_architecture(checkpoint_path: Path) -> dict:
    """Infer observation channels, RSSM size, action count, and actor dist from weights."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = (
        checkpoint["agent_state_dict"]
        if isinstance(checkpoint, dict) and "agent_state_dict" in checkpoint
        else checkpoint
    )

    clean_keys = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

    channels = 3
    for key, tensor in clean_keys.items():
        if "encoder._cnn.layers.0.weight" in key:
            channels = int(tensor.shape[1])
            break

    dyn_deter = 512
    for key, tensor in clean_keys.items():
        if "dynamics.W" in key:
            dyn_deter = int(tensor.shape[1])
            break

    action_dim = len(UNIVERSAL_ACTION_VECTORS)
    for key, tensor in clean_keys.items():
        if key.endswith("_task_behavior.actor.mean_layer.weight"):
            action_dim = int(tensor.shape[0])
            break

    has_std_layer = any(
        key.endswith("_task_behavior.actor.std_layer.weight") for key in clean_keys
    )
    actor_cfg = (
        {"dist": "normal", "std": "learned"}
        if has_std_layer
        else {"dist": "onehot", "std": "none"}
    )

    return {
        "obs_shape": (64, 64, channels),
        "dyn_deter": dyn_deter,
        "action_dim": action_dim,
        "actor": actor_cfg,
    }


class DreamerV3Adapter:
    """Benchmark adapter wrapping a trained DreamerV3Agent checkpoint."""

    def __init__(self, checkpoint_path: Optional[str], device: Optional[str] = None):
        if not checkpoint_path:
            raise ValueError("DreamerV3Adapter requires a valid checkpoint_path.")

        resolved_path = Path(checkpoint_path)
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"DreamerV3 checkpoint not found at '{resolved_path}'. "
                "Refusing to fall back to a random policy during benchmarking."
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        arch = _inspect_checkpoint_architecture(resolved_path)
        self.obs_shape = arch["obs_shape"]
        self.action_dim = arch["action_dim"]
        self._action_vectors = UNIVERSAL_ACTION_VECTORS

        agent_config = {
            "device": self.device,
            "obs_shape": self.obs_shape,
            "action_dim": self.action_dim,
            "num_actions": self.action_dim,
            "dyn_deter": arch["dyn_deter"],
            "actor": arch["actor"],
            "compile": False,
        }

        self._tmp_dir = tempfile.TemporaryDirectory(prefix="dreamer_eval_")
        self.agent = DreamerV3Agent(agent_config, run_dir=Path(self._tmp_dir.name))
        self.agent.load(str(resolved_path))
        self._is_first = True
        print(
            f"DreamerV3 loaded from {resolved_path} "
            f"(obs={self.obs_shape}, actions={self.action_dim}, actor={arch['actor']['dist']})"
        )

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

    def select_action(self, obs, health=100, ammo=50, frags=0):
        """Return a 7-button universal action vector [FWD, BWD, L, R, TL, TR, ATK]."""
        preproc = self._preprocess_obs(obs)
        action_idx = int(
            self.agent.select_action(preproc, eval_mode=True, is_first=self._is_first)
        )
        self._is_first = False
        if 0 <= action_idx < len(self._action_vectors):
            return list(self._action_vectors[action_idx])
        return [0] * 7

    def reset(self):
        self.agent.reset_state(eval_mode=True)
        self._is_first = True
