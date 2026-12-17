
import unittest
import numpy as np
import torch
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add src to path
project_root = Path(__file__).resolve().parents[2]
if str(project_root / "src") not in sys.path:
    sys.path.append(str(project_root / "src"))

from doom_agent.algorithms.dreamer.v3.replay_buffer import ReplayBuffer
from doom_agent.algorithms.dreamer.v3.callbacks import (
    MetricsCallback,
    ImaginationVideoCallback,
    VideoRecorderCallback,
)
from doom_agent.algorithms.dreamer.v3.doom_envs import defend_actions
from doom_agent.algorithms.dreamer.v3.train import flip_actions

class TestAdvancedFeatures(unittest.TestCase):
    
    def test_replay_buffer_flip(self):
        """Test that horizontal flipping works and doesn't have stride issues."""
        seq_len = 5
        buffer = ReplayBuffer(capacity=100, obs_shape=(4, 4, 3), sequence_length=seq_len)
        
        # Add some data: a 4x4 image with a pattern
        # Left side is 1s, right side is 0s
        obs = np.zeros((4, 4, 3), dtype=np.uint8)
        obs[:, :2, :] = 255 
        
        for _ in range(seq_len + 1):
            buffer.add(obs, 0, 0.0, 0.0, False)
            
        # Sample with flip
        batch = buffer.sample(batch_size=1, horizontal_flip=True)
        
        self.assertIsNotNone(batch)
        obs_batch = batch['obs'] # torch.Tensor
        
        # Check shape (B, T, H, W, C)
        self.assertEqual(obs_batch.shape, (1, seq_len, 4, 4, 3))
        
        # Check if flipped: Left side should now be 0s, right side 255s
        # Original: [255, 255, 0, 0]
        # Flipped: [0, 0, 255, 255]
        flipped_obs = obs_batch[0, 0].numpy()
        self.assertEqual(flipped_obs[0, 0, 0], 0)
        self.assertEqual(flipped_obs[0, 3, 0], 255)
        
        # Regression test for stride issue: torch.as_tensor on a flipped array
        # should not crash if we used .copy() in the implementation
        # (The test above already confirms it didn't crash because obs_batch existed)
        
    def test_flip_actions(self):
        """Test that action remapping for symmetry is correct."""
        # Universal set indices: 3:TL, 4:TR, 5:TL+ATK, 6:TR+ATK, 7:SL, 8:SR, 10:FWD+TL, 11:FWD+TR
        # TL (3) -> TR (4)
        a = torch.tensor([3, 4, 5, 6, 7, 8, 10, 11, 0, 1, 2, 9])
        expected = torch.tensor([4, 3, 6, 5, 8, 7, 11, 10, 0, 1, 2, 9])
        
        flipped = flip_actions(a)
        torch.testing.assert_close(flipped, expected)

        # Scenario-aware flip for defend_the_center (0:TL, 1:TR, 2:ATK, 3:NOOP)
        defend_a = torch.tensor([0, 1, 2, 3])
        defend_expected = torch.tensor([1, 0, 2, 3])
        torch.testing.assert_close(
            flip_actions(defend_a, action_table=defend_actions()), defend_expected
        )

    def test_replay_buffer_multi_env_no_interleaving_and_ring_wrap(self):
        """Sequences must stay within a single env and remain strictly chronological after wrap-around."""
        n_envs = 4
        seq_len = 5
        capacity_per_env = 10
        buf = ReplayBuffer(
            capacity=n_envs * capacity_per_env,
            sequence_length=seq_len,
            obs_shape=(2, 2, 1),
            n_envs=n_envs,
        )

        # Write 17 steps per env (wraps ring buffer beyond capacity_per_env=10).
        # Encode env_idx in obs[0,0,0] and step t in reward.
        for t in range(17):
            for env_idx in range(n_envs):
                obs = np.full((2, 2, 1), env_idx, dtype=np.uint8)
                buf.add(obs, action=env_idx, reward=float(t), done=0.0, is_first=(t == 0), env_idx=env_idx)

        batch = buf.sample(batch_size=64)
        self.assertIsNotNone(batch)
        obs_b = batch['obs'].numpy()       # (B, T, 2, 2, 1)
        rew_b = batch['reward'].numpy()    # (B, T)

        for b in range(64):
            # All frames in a sequence must belong to the same environment
            env_ids = obs_b[b, :, 0, 0, 0]
            self.assertTrue(np.all(env_ids == env_ids[0]), f"Interleaved envs in sequence: {env_ids}")
            # Timesteps must increase strictly by +1 (no circular wrap discontinuity)
            diffs = np.diff(rew_b[b])
            np.testing.assert_array_equal(diffs, np.ones(seq_len - 1, dtype=np.float32))

    def test_video_recorder_threshold_trigger_with_parallel_steps(self):
        """VideoRecorderCallback triggers even when n_envs does not divide render_freq."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            cb = VideoRecorderCallback(
                eval_env=MagicMock(),
                agent=MagicMock(),
                save_path=tmpdir,
                render_freq=50_000,
            )
            triggered_steps = [s for s in range(12, 110_000, 12) if cb.should_record(s)]
            self.assertEqual(len(triggered_steps), 2)
            self.assertGreaterEqual(triggered_steps[0], 50_000)
            self.assertLess(triggered_steps[0], 50_012)
            self.assertGreaterEqual(triggered_steps[1], 100_000)

    def test_metrics_callback_detailed(self):
        """MetricsCallback logs gameplay & NM512 losses locally without W&B and batches W&B logs."""
        import tempfile
        patch_target = 'doom_agent.algorithms.dreamer.v3.callbacks.metrics.SummaryWriter'
        with tempfile.TemporaryDirectory() as tmpdir, patch(patch_target) as mock_writer_class:
            mock_writer = mock_writer_class.return_value
            callback = MetricsCallback(log_path=tmpdir)
            
            info = {'frags': 10, 'health': 80, 'ammo': 50, 'ammo_consumed': 12}
            callback.log_episode(1, 100.0, 200, 10.5, step=1000, info=info)
            
            calls = [call[0][0] for call in mock_writer.add_scalar.call_args_list]
            self.assertIn('gameplay/frags', calls)
            self.assertIn('gameplay/health_remaining', calls)
            self.assertIn('gameplay/ammo_remaining', calls)
            self.assertIn('gameplay/ammo_consumed', calls)
            # Stored locally even when wandb is inactive
            self.assertEqual(callback.metrics['frags'], [10])
            self.assertEqual(callback.metrics['health'], [80])
            self.assertEqual(callback.metrics['ammo'], [50])
            self.assertEqual(callback.metrics['ammo_consumed'], [12])

            # NM512 loss keys populate JSON lists and batch into a single wandb.log call
            with patch('doom_agent.algorithms.dreamer.v3.callbacks.metrics.wandb') as mock_wb:
                mock_wb.run = MagicMock()
                callback.log_training(1000, model_loss=1.5, actor_loss=-0.3, value_loss=0.8, fps=42.0)
                self.assertEqual(callback.metrics['world_model_losses'], [1.5])
                self.assertEqual(callback.metrics['actor_losses'], [-0.3])
                self.assertEqual(callback.metrics['critic_losses'], [0.8])
                self.assertEqual(mock_wb.log.call_count, 1)

    def test_imagination_callback(self):
        """ImaginationVideoCallback logs Truth/Pred/Error videos via predict_imagination_video."""
        import tempfile
        agent = MagicMock()
        agent.predict_imagination_video.return_value = torch.rand((2, 8, 64 * 3, 64, 3))
        with tempfile.TemporaryDirectory() as tmpdir, patch(
            'doom_agent.algorithms.dreamer.v3.callbacks.imagination.SummaryWriter'
        ) as mock_writer_cls:
            mock_writer = mock_writer_cls.return_value
            callback = ImaginationVideoCallback(agent, tmpdir, render_freq=100)
            self.assertTrue(callback.should_render(100))
            callback.record_imagination(100, batch={})
            mock_writer.add_video.assert_called_once()
            logged_tensor = mock_writer.add_video.call_args[0][1]
            self.assertEqual(tuple(logged_tensor.shape), (1, 8, 3, 64 * 3, 64))
            callback.close()
            mock_writer.close.assert_called_once()

    def test_dynamic_transition_logic(self):
        """Test the logic of dynamic transitions (Auto-Curriculum)."""
        # Mock a stage with a target reward
        stage = MagicMock()
        stage.target_reward = 30.0
        stage.timesteps = 100_000
        
        # Reward below threshold
        eval_reward = 25.0
        should_transition = stage.target_reward is not None and eval_reward >= stage.target_reward
        self.assertFalse(should_transition)
        
        # Reward at threshold
        eval_reward = 30.0
        should_transition = stage.target_reward is not None and eval_reward >= stage.target_reward
        self.assertTrue(should_transition)
        
        # Reward above threshold
        eval_reward = 45.0
        should_transition = stage.target_reward is not None and eval_reward >= stage.target_reward
        self.assertTrue(should_transition)

if __name__ == '__main__':
    unittest.main()
