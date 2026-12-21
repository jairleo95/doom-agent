"""
Experience replay buffer for Dreamer V3.
Stores trajectories in per-environment circular buffers so sampled sequences
are always chronologically contiguous within a single environment.
"""

import numpy as np
import torch


class ReplayBuffer:
    """High-throughput multi-environment sequence replay buffer for Dreamer V3."""

    def __init__(
        self,
        capacity=1_000_000,
        sequence_length=50,
        obs_shape=(64, 64, 1),
        n_envs=1,
        vector_dim=0,
    ):
        if n_envs < 1:
            raise ValueError(f"n_envs must be >= 1, got {n_envs}")
        if sequence_length < 1:
            raise ValueError(f"sequence_length must be >= 1, got {sequence_length}")

        self.n_envs = int(n_envs)
        self.sequence_length = int(sequence_length)
        self.obs_shape = tuple(obs_shape)
        self.vector_dim = int(vector_dim)
        self.capacity_per_env = max(self.sequence_length, int(capacity) // self.n_envs)
        self.capacity = self.capacity_per_env * self.n_envs

        # Pre-allocate per-environment circular buffers to prevent interleaving trajectories
        self.obs = np.zeros((self.n_envs, self.capacity_per_env) + self.obs_shape, dtype=np.uint8)
        self.vectors = (
            np.zeros((self.n_envs, self.capacity_per_env, self.vector_dim), dtype=np.float32)
            if self.vector_dim > 0
            else None
        )
        self.actions = np.zeros((self.n_envs, self.capacity_per_env), dtype=np.int32)
        self.rewards = np.zeros((self.n_envs, self.capacity_per_env), dtype=np.float32)
        self.dones = np.zeros((self.n_envs, self.capacity_per_env), dtype=np.float32)
        self.is_firsts = np.zeros((self.n_envs, self.capacity_per_env), dtype=np.float32)

        self.write_pos = np.zeros(self.n_envs, dtype=np.int64)
        self.env_sizes = np.zeros(self.n_envs, dtype=np.int64)
        self.env_full = np.zeros(self.n_envs, dtype=bool)
        self._seq_offsets = np.arange(self.sequence_length, dtype=np.int64)

    @property
    def size(self) -> int:
        return int(self.env_sizes.sum())

    def add(self, observation, action, reward, done, is_first, env_idx=0, vector=None):
        """Append a single transition to the specified environment's ring buffer."""
        if not (0 <= env_idx < self.n_envs):
            raise IndexError(f"env_idx {env_idx} out of range for n_envs={self.n_envs}")

        pos = int(self.write_pos[env_idx])
        self.obs[env_idx, pos] = observation
        if self.vectors is not None:
            if vector is not None:
                self.vectors[env_idx, pos] = vector
            else:
                self.vectors[env_idx, pos] = 0.0
        self.actions[env_idx, pos] = action
        self.rewards[env_idx, pos] = reward
        self.dones[env_idx, pos] = done
        self.is_firsts[env_idx, pos] = is_first

        next_pos = (pos + 1) % self.capacity_per_env
        self.write_pos[env_idx] = next_pos
        if next_pos == 0:
            self.env_full[env_idx] = True
        self.env_sizes[env_idx] = self.capacity_per_env if self.env_full[env_idx] else next_pos

    def _valid_sequence_counts(self) -> np.ndarray:
        """Number of valid contiguous sequences available in each environment slot."""
        return np.maximum(0, self.env_sizes - self.sequence_length + 1)

    def _sample_indices(self, batch_size: int):
        """Sample (env_indices, time_indices) without crossing env or ring boundaries."""
        valid_counts = self._valid_sequence_counts()
        total_valid = int(valid_counts.sum())
        if total_valid == 0:
            return None, None

        probs = valid_counts.astype(np.float64) / total_valid
        env_indices = np.random.choice(self.n_envs, size=batch_size, p=probs)

        # Oldest transition sits at write_pos once full, or at 0 while still filling.
        origins = np.where(self.env_full[env_indices], self.write_pos[env_indices], 0)
        rel_starts = np.floor(
            np.random.random(batch_size) * valid_counts[env_indices]
        ).astype(np.int64)

        time_indices = (
            origins[:, None] + rel_starts[:, None] + self._seq_offsets[None, :]
        ) % self.capacity_per_env
        return env_indices, time_indices

    def sample(self, batch_size, horizontal_flip=False):
        """Sample coherent temporal sequences using vectorized per-env ring lookups."""
        env_indices, time_indices = self._sample_indices(batch_size)
        if env_indices is None:
            return None

        env_col = env_indices[:, None]
        obs_batch = self.obs[env_col, time_indices]
        if horizontal_flip:
            # Batch shape is (B, T, H, W, C); flip along Width (axis=3) and copy for contiguous strides
            obs_batch = np.flip(obs_batch, axis=3).copy()

        batch = {
            'obs': torch.as_tensor(obs_batch, dtype=torch.uint8),
            'action': torch.as_tensor(self.actions[env_col, time_indices], dtype=torch.long),
            'reward': torch.as_tensor(self.rewards[env_col, time_indices], dtype=torch.float32),
            'done': torch.as_tensor(self.dones[env_col, time_indices], dtype=torch.float32),
            'is_first': torch.as_tensor(self.is_firsts[env_col, time_indices], dtype=torch.float32),
        }
        if self.vectors is not None:
            batch['vector'] = torch.as_tensor(self.vectors[env_col, time_indices], dtype=torch.float32)
        return batch

    def __len__(self):
        return self.size
