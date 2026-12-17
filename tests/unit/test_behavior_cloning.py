import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Add src to sys.path
root_dir = Path(__file__).resolve().parents[2]
if str(root_dir / "src") not in sys.path:
    sys.path.append(str(root_dir / "src"))

from doom_agent.common.actions import map_button_vectors_to_action_indices
from doom_agent.data.dataset import OfflineDoomDataset, compute_is_first_flags


class TestBehaviorCloning(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp())
        self.data_dir = self.test_dir / "data"
        self.data_dir.mkdir()

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def create_dummy_npz(self, path, n_steps=100, done_indices=None):
        obs = np.random.randint(0, 255, (n_steps, 64, 64, 3), dtype=np.uint8)
        actions = np.random.randint(0, 2, (n_steps, 7), dtype=np.int8)
        rewards = np.random.rand(n_steps).astype(np.float32)
        dones = np.zeros(n_steps, dtype=bool)
        if done_indices is None:
            dones[-1] = True
        else:
            for idx in done_indices:
                dones[idx] = True

        np.savez_compressed(path, obs=obs, actions=actions, rewards=rewards, dones=dones)

    def test_dataset_loading_and_exact_fit(self):
        """OfflineDoomDataset slices exact-fit chunks without dropping the final sequence."""
        subdir = self.data_dir / "loading"
        subdir.mkdir()
        self.create_dummy_npz(subdir / "chunk_0000.npz", n_steps=100)

        seq_len = 50
        dataset = OfflineDoomDataset(subdir, seq_length=seq_len)

        batches = list(dataset)
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual(batch['obs'].shape, (seq_len, 64, 64, 3))
            self.assertEqual(batch['action'].shape, (seq_len,))
            self.assertEqual(batch['reward'].shape, (seq_len,))
            self.assertEqual(batch['done'].shape, (seq_len,))
            self.assertEqual(batch['is_first'].shape, (seq_len,))

    def test_universal_action_vector_mapping(self):
        """Multi-hot 7-button vectors map accurately to 12 universal discrete actions."""
        subdir = self.data_dir / "action"
        subdir.mkdir()

        # Verify exact matches & prioritized compound fallbacks:
        # [FWD, BWD, L, R, TL, TR, ATK]
        vectors = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],  # exact -> 0 (FWD)
                [0, 0, 0, 0, 0, 0, 1],  # exact -> 1 (ATK)
                [1, 0, 0, 0, 0, 0, 1],  # exact -> 2 (FWD+ATK)
                [0, 0, 0, 0, 1, 0, 0],  # exact -> 3 (TL)
                [0, 0, 0, 0, 0, 1, 0],  # exact -> 4 (TR)
                [0, 0, 0, 0, 1, 0, 1],  # exact -> 5 (TL+ATK)
                [0, 0, 0, 0, 0, 1, 1],  # exact -> 6 (TR+ATK)
                [0, 0, 1, 0, 0, 0, 0],  # exact -> 7 (SL)
                [0, 0, 0, 1, 0, 0, 0],  # exact -> 8 (SR)
                [0, 1, 0, 0, 0, 0, 0],  # exact -> 9 (BWD)
                [1, 0, 0, 0, 1, 0, 0],  # exact -> 10 (FWD+TL)
                [1, 0, 0, 0, 0, 1, 0],  # exact -> 11 (FWD+TR)
                [1, 0, 0, 0, 1, 0, 1],  # compound FWD+TL+ATK -> 5 (TL+ATK, preserves aim+shoot)
                [0, 1, 0, 0, 0, 1, 0],  # compound BWD+TR -> 4 (TR, preserves turning)
            ],
            dtype=np.int8,
        )
        expected = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 5, 4], dtype=np.int64)
        mapped = map_button_vectors_to_action_indices(vectors)
        np.testing.assert_array_equal(mapped, expected)

        # Also verify end-to-end inside OfflineDoomDataset
        n_steps = 50
        attack_vecs = np.zeros((n_steps, 7), dtype=np.int8)
        attack_vecs[:, 6] = 1  # ATTACK -> universal index 1 (not 6!)
        np.savez_compressed(
            subdir / "chunk_attack.npz",
            obs=np.zeros((n_steps, 64, 64, 3), dtype=np.uint8),
            actions=attack_vecs,
            rewards=np.zeros(n_steps, dtype=np.float32),
            dones=np.zeros(n_steps, dtype=bool),
        )
        batches = list(OfflineDoomDataset(subdir, seq_length=50))
        self.assertEqual(len(batches), 1)
        np.testing.assert_array_equal(batches[0]['action'], np.full(50, 1, dtype=np.int64))

    def test_is_first_derived_from_dones(self):
        """Episode boundaries (`done[t] == True`) set `is_first[t + 1] == 1.0` across slices."""
        dones = np.array([False, False, True, False, True, False], dtype=bool)
        is_first = compute_is_first_flags(dones)
        np.testing.assert_array_equal(
            is_first, np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
        )

        subdir = self.data_dir / "episodes"
        subdir.mkdir()
        # Done at step 19 (inside first slice) and step 49 (boundary into second slice)
        self.create_dummy_npz(subdir / "chunk_eps.npz", n_steps=100, done_indices=[19, 49, 75])
        batches = list(OfflineDoomDataset(subdir, seq_length=50))
        self.assertEqual(len(batches), 2)

        # Slice 0 covers steps 0..49 -> is_first at 0 and 20
        self.assertEqual(batches[0]['is_first'][0], 1.0)
        self.assertEqual(batches[0]['is_first'][20], 1.0)
        self.assertEqual(batches[0]['is_first'][19], 0.0)

        # Slice 1 covers steps 50..99 -> is_first at 0 (from done[49]) and 26 (from done[75])
        self.assertEqual(batches[1]['is_first'][0], 1.0)
        self.assertEqual(batches[1]['is_first'][26], 1.0)
        self.assertEqual(batches[1]['is_first'][25], 0.0)


if __name__ == '__main__':
    unittest.main()
