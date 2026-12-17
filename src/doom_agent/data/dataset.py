import random
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from torch.utils.data import IterableDataset

from doom_agent.common.actions import (
    UNIVERSAL_ACTION_VECTORS,
    map_button_vectors_to_action_indices,
)


def compute_is_first_flags(dones: np.ndarray) -> np.ndarray:
    """
    Derive DreamerV3 `is_first` episode-start markers from a sequence of `done`
    flags. Step 0 starts an episode, and any step immediately following a
    terminal step (`done[t - 1] == True`) starts a new episode.
    """
    n_steps = len(dones)
    is_first = np.zeros(n_steps, dtype=np.float32)
    if n_steps > 0:
        is_first[0] = 1.0
    if n_steps > 1:
        is_first[1:] = np.asarray(dones[:-1], dtype=np.bool_).astype(np.float32)
    return is_first


class OfflineDoomDataset(IterableDataset):
    """
    Streams offline demonstration trajectories from collected .npz chunks for
    Behavior Cloning / Offline RL pre-training.
    """

    def __init__(
        self,
        data_dir,
        seq_length: int = 50,
        action_dim: int = len(UNIVERSAL_ACTION_VECTORS),
        action_table: Optional[Sequence[Sequence[int]]] = None,
    ):
        """
        Args:
            data_dir: Directory containing .npz replay chunks.
            seq_length: Length of temporal sequences to yield.
            action_dim: Expected number of discrete action indices (default 12 for universal set).
            action_table: Optional explicit table of button vectors corresponding to each
                discrete action index. Defaults to UNIVERSAL_ACTION_VECTORS.
        """
        self.data_dir = Path(data_dir)
        self.files = sorted(list(self.data_dir.glob("*.npz")))
        self.seq_length = int(seq_length)
        self.action_dim = int(action_dim)
        self.action_table = (
            UNIVERSAL_ACTION_VECTORS if action_table is None else list(action_table)
        )

        if not self.files:
            print(f"⚠️ Warning: No .npz files found in {data_dir}")

    def _convert_actions(self, raw_actions: np.ndarray) -> np.ndarray:
        """Convert either 1D discrete indices or 2D multi-hot button vectors to action indices."""
        if raw_actions.ndim > 1:
            return map_button_vectors_to_action_indices(raw_actions, self.action_table)
        return np.asarray(raw_actions, dtype=np.int64)

    def __iter__(self):
        """Yield non-overlapping temporal sequences `(T, ...)` matching DreamerV3 batch format."""
        files = list(self.files)
        random.shuffle(files)

        for file_path in files:
            try:
                with np.load(file_path) as data:
                    obs = data['obs']          # (N, H, W, C) uint8
                    actions = data['actions']  # (N, 7) multi-hot or (N,) indices
                    rewards = data['rewards']  # (N,) float32
                    dones = data['dones']      # (N,) bool/float

                n_steps = len(obs)
                if n_steps < self.seq_length:
                    continue

                action_indices = self._convert_actions(actions)
                full_is_first = compute_is_first_flags(dones)
                dones_f32 = np.asarray(dones, dtype=np.float32)
                rewards_f32 = np.asarray(rewards, dtype=np.float32)

                for start in range(0, n_steps - self.seq_length + 1, self.seq_length):
                    end = start + self.seq_length
                    yield {
                        'obs': obs[start:end],
                        'action': action_indices[start:end],
                        'reward': rewards_f32[start:end],
                        'done': dones_f32[start:end],
                        'is_first': full_is_first[start:end],
                    }

            except Exception as e:
                print(f"❌ Error loading {file_path}: {e}")
                continue

    def __len__(self):
        return len(self.files) * 20
