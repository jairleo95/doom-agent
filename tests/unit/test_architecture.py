"""Unit tests for the refactored SOLID architecture: CheckpointManager, Pretrainer, BaseAgent, and configs."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from hydra import compose, initialize_config_dir

project_root = Path(__file__).resolve().parents[2]
if str(project_root / "src") not in sys.path:
    sys.path.append(str(project_root / "src"))

from doom_agent.algorithms.dreamer.v3.checkpoint_manager import CheckpointManager
from doom_agent.algorithms.dreamer.v3.pretrainer import BehaviorCloningPretrainer
from doom_agent.baselines import RandomAdapter
from doom_agent.common.actions import UNIVERSAL_ACTION_VECTORS
from doom_agent.core.interfaces import BaseAgent
from doom_agent.paths import CONFIGS_DIR


class _DummyAgent:
    def __init__(self):
        self.saved_paths = []
        self.bc_steps = 0

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ckpt")
        self.saved_paths.append(p)

    def train_bc_step(self, batch):
        self.bc_steps += 1
        return {"total_loss": 1.0, "bc_loss": 0.4, "bc_accuracy": 0.75}


class TestRefactoredArchitecture(unittest.TestCase):
    def test_checkpoint_manager_threshold_and_rotation(self):
        """CheckpointManager saves across non-dividing steps and rotates to keep_last_k."""
        with tempfile.TemporaryDirectory() as tmpdir:
            agent = _DummyAgent()
            mgr = CheckpointManager(
                ckpt_dir=Path(tmpdir),
                run_id="test_run",
                interval_steps=100,
                keep_last_k=2,
            )

            # Simulate n_envs=12 step increments crossing 100, 200, 300, 400
            for step in range(12, 420, 12):
                mgr.maybe_save_periodic(agent, "skill2", step)

            stage_files = sorted((Path(tmpdir) / "skill2").glob("*.pt"))
            self.assertEqual(len(stage_files), 2)
            # Best model persistence
            self.assertIsNotNone(mgr.maybe_save_best(agent, 10.0))
            self.assertIsNone(mgr.maybe_save_best(agent, 9.5))
            self.assertTrue((Path(tmpdir) / "best_model.pt").exists())

    def test_bc_pretrainer_runs_and_saves_pretrained_checkpoint(self):
        """BehaviorCloningPretrainer loads .npz chunks, calls train_bc_step, and saves pretrained_bc.pt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "replays"
            ckpt_dir = Path(tmpdir) / "ckpts"
            data_dir.mkdir()

            n_steps = 40
            np.savez_compressed(
                data_dir / "chunk_0000.npz",
                obs=np.zeros((n_steps, 64, 64, 3), dtype=np.uint8),
                actions=np.zeros((n_steps, 7), dtype=np.int8),
                rewards=np.zeros(n_steps, dtype=np.float32),
                dones=np.zeros(n_steps, dtype=bool),
            )

            agent = _DummyAgent()
            mgr = CheckpointManager(ckpt_dir=ckpt_dir, run_id="bc_test")
            pretrainer = BehaviorCloningPretrainer(
                agent=agent,
                action_table=UNIVERSAL_ACTION_VECTORS,
                batch_size=2,
                seq_length=10,
                num_workers=0,
                log_interval=2,
            )

            metrics = pretrainer.run(str(data_dir), steps=3, checkpoint_manager=mgr)
            self.assertEqual(agent.bc_steps, 3)
            self.assertIn("bc_accuracy", metrics)
            self.assertTrue((ckpt_dir / "pretrained_bc.pt").exists())

    def test_random_adapter_conforms_to_base_agent_protocol(self):
        """RandomAdapter satisfies the runtime-checkable BaseAgent protocol."""
        agent = RandomAdapter()
        self.assertIsInstance(agent, BaseAgent)
        obs = np.zeros((64, 64, 3), dtype=np.uint8)
        act = agent.select_action(obs)
        self.assertEqual(len(act), 7)
        agent.reset()

    def test_centralized_hydra_configs_compose_cleanly(self):
        """All hardware profiles in root `configs/` compose with discrete onehot defaults."""
        expected_envs = {
            "rtx3060": 12,
            "rtx5090": 16,
            "rtx6000ada": 16,
            "rtx6000_peak": 64,
            "h200": 18,
        }
        with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_DIR)):
            for hw, n_envs in expected_envs.items():
                cfg = compose(config_name="config", overrides=[f"hardware={hw}"])
                self.assertEqual(cfg.agent.n_envs, n_envs, f"Unexpected n_envs for {hw}")
                self.assertEqual(cfg.agent.actor.dist, "onehot")
                self.assertEqual(cfg.agent.imag_gradient, "reinforce")


if __name__ == "__main__":
    unittest.main()

