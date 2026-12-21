"""
Comprehensive unit & regression tests for all Top 4 ViZDoom SOTA algorithms:
1. DreamerV3.1 (multimodal vector obs, soft BC->RL critic warmup, 14-action combat symmetry)
2. Mamba-PPO + V-SimBa & PQN + V-SimBa (model-free SOTA)
3. R2I (SSM World Model) & TWISTER (Causal Transformer + AC-CPC World Model)
4. EfficientZero V2 (World Model + Latent MCTS + SimSiam Consistency)
5. BaseAgent adapter conformance & Hydra config composition for all new agents.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir

project_root = Path(__file__).resolve().parents[2]
if str(project_root / "src") not in sys.path:
    sys.path.append(str(project_root / "src"))

from doom_agent.algorithms.dreamer.v3.agent import DreamerV3Agent
from doom_agent.algorithms.dreamer.v3.replay_buffer import ReplayBuffer
from doom_agent.algorithms.dreamer.v3.trainer import flip_actions
from doom_agent.algorithms.efficientzero_v2 import EfficientZeroV2Agent
from doom_agent.algorithms.mamba_ppo import MambaPPOAgent
from doom_agent.algorithms.pqn import PQNAgent
from doom_agent.algorithms.r2i import R2IAgent
from doom_agent.algorithms.twister import TWISTERAgent
from doom_agent.baselines import (
    EfficientZeroV2Adapter,
    MambaPPOAdapter,
    PQNAdapter,
    R2IAdapter,
    TWISTERAdapter,
)
from doom_agent.common.actions import COMBAT_ACTION_VECTORS
from doom_agent.core.interfaces import BaseAgent
from doom_agent.paths import CONFIGS_DIR


def _make_seq_batch(batch_size=2, seq_len=8, obs_shape=(64, 64, 3), action_dim=12, vector_dim=5):
    batch = {
        "obs": torch.randint(0, 255, (batch_size, seq_len, *obs_shape), dtype=torch.uint8),
        "action": torch.randint(0, action_dim, (batch_size, seq_len), dtype=torch.long),
        "reward": torch.randn((batch_size, seq_len), dtype=torch.float32),
        "done": torch.zeros((batch_size, seq_len), dtype=torch.float32),
        "is_first": torch.zeros((batch_size, seq_len), dtype=torch.float32),
    }
    batch["is_first"][:, 0] = 1.0
    if vector_dim > 0:
        batch["vector"] = torch.rand((batch_size, seq_len, vector_dim), dtype=torch.float32)
    return batch


class TestTop4Algorithms(unittest.TestCase):
    def test_dreamer_v3_1_multimodal_critic_warmup_and_combat_actions(self):
        """DreamerV3.1 supports 5D vector MLP obs, freezes actor during critic warmup, and flips 14 combat actions."""
        # Verify 14-action combat symmetry (12: SL+ATK <-> 13: SR+ATK)
        flipped = flip_actions(torch.tensor([12, 13, 0, 1]), action_table=COMBAT_ACTION_VECTORS)
        torch.testing.assert_close(flipped, torch.tensor([13, 12, 0, 1]))

        # Verify ReplayBuffer stores multimodal vector telemetry cleanly
        buf = ReplayBuffer(capacity=40, sequence_length=5, obs_shape=(64, 64, 3), n_envs=2, vector_dim=5)
        for t in range(6):
            for e in range(2):
                buf.add(
                    np.zeros((64, 64, 3), dtype=np.uint8),
                    action=1,
                    reward=1.0,
                    done=0.0,
                    is_first=(t == 0),
                    env_idx=e,
                    vector=np.full(5, float(e + 1), dtype=np.float32),
                )
        sampled = buf.sample(batch_size=4)
        self.assertIn("vector", sampled)
        self.assertEqual(tuple(sampled["vector"].shape), (4, 5, 5))

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "device": "cpu",
                "compile": False,
                "precision": 32,
                "obs_shape": (64, 64, 3),
                "action_dim": 14,
                "num_actions": 14,
                "use_vector_obs": True,
                "vector_dim": 5,
                "dyn_hidden": 32,
                "dyn_deter": 32,
                "dyn_stoch": 4,
                "dyn_discrete": 4,
                "units": 32,
                "imag_horizon": 4,
                "encoder": {"mlp_keys": "$^", "cnn_keys": "image", "cnn_depth": 8, "mlp_layers": 1, "mlp_units": 32},
                "decoder": {"mlp_keys": "$^", "cnn_keys": "image", "cnn_depth": 8, "mlp_layers": 1, "mlp_units": 32},
            }
            agent = DreamerV3Agent(cfg, run_dir=tmpdir)
            self.assertEqual(agent.vector_dim, 5)
            self.assertEqual(agent.config.encoder.mlp_keys, "vector")

            obs = np.zeros((64, 64, 3), dtype=np.uint8)
            act = agent.select_action(obs, eval_mode=True, is_first=True, vector=np.ones(5, dtype=np.float32))
            self.assertTrue(0 <= int(act) < 14)

            # Actor weights must stay identical during critic warmup
            actor_before = [p.detach().clone() for p in agent._raw_agent._task_behavior.actor.parameters()]
            batch = _make_seq_batch(batch_size=2, seq_len=5, action_dim=14, vector_dim=5)
            metrics = agent.train_critic_warmup_step(batch)
            self.assertEqual(metrics["critic_warmup"], 1.0)
            for p_before, p_after in zip(actor_before, agent._raw_agent._task_behavior.actor.parameters()):
                torch.testing.assert_close(p_before, p_after)

    def test_mamba_ppo_lifecycle_and_adapter(self):
        """Mamba-PPO: select_action, isolated eval state, PPO update, save/load, BaseAgent adapter."""
        cfg = {
            "device": "cpu",
            "obs_shape": (64, 64, 3),
            "action_dim": 14,
            "embed_dim": 32,
            "ssm_layers": 1,
            "ssm_state_dim": 8,
            "simba_blocks": 1,
            "update_epochs": 2,
            "minibatch_envs": 2,
            "use_vector_obs": True,
            "vector_dim": 5,
        }
        agent = MambaPPOAgent(cfg)
        obs_b = np.random.randint(0, 255, (3, 64, 64, 3), dtype=np.uint8)
        vec_b = np.random.rand(3, 5).astype(np.float32)
        acts, lps, vals = agent.act_and_value(obs_b, eval_mode=False, is_first=[True] * 3, vector=vec_b)
        self.assertEqual(acts.shape, (3,))
        train_state_copy = agent.train_state[0].clone()

        # Isolated eval state must not alter train_state
        agent.reset_state(eval_mode=True)
        eval_act = agent.select_action(obs_b[0], eval_mode=True, is_first=True, vector=vec_b[0])
        self.assertTrue(0 <= eval_act < 14)
        torch.testing.assert_close(agent.train_state[0], train_state_copy)

        rollout = _make_seq_batch(batch_size=4, seq_len=6, action_dim=14, vector_dim=5)
        rollout["log_prob"] = torch.full((4, 6), -2.5)
        rollout["value"] = torch.zeros((4, 6))
        rollout["next_value"] = torch.zeros((4,))
        metrics = agent.update(rollout)
        for k in ("policy_loss", "value_loss", "entropy", "approx_kl"):
            self.assertIn(k, metrics)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = str(Path(tmpdir) / "mamba_ppo.pt")
            agent.save(ckpt)
            adapter = MambaPPOAdapter(ckpt, device="cpu")
            self.assertIsInstance(adapter, BaseAgent)
            self.assertEqual(len(adapter.select_action(obs_b[0])), 7)
            adapter.reset()

    def test_pqn_lifecycle_and_adapter(self):
        """PQN + V-SimBa: online Q(lambda) update without target network, epsilon decay, BaseAgent adapter."""
        cfg = {
            "device": "cpu",
            "obs_shape": (64, 64, 3),
            "action_dim": 12,
            "embed_dim": 32,
            "simba_blocks": 1,
            "use_gru": True,
            "update_epochs": 2,
            "minibatch_envs": 2,
            "use_vector_obs": True,
            "vector_dim": 5,
        }
        agent = PQNAgent(cfg)
        obs_b = np.random.randint(0, 255, (4, 64, 64, 3), dtype=np.uint8)
        acts = agent.select_action(obs_b, eval_mode=False, is_first=[True] * 4)
        self.assertEqual(acts.shape, (4,))
        self.assertEqual(agent.steps_seen, 4)

        rollout = _make_seq_batch(batch_size=4, seq_len=6, action_dim=12, vector_dim=5)
        rollout["next_obs"] = torch.randint(0, 255, (4, 64, 64, 3), dtype=torch.uint8)
        rollout["next_vector"] = torch.rand((4, 5), dtype=torch.float32)
        metrics = agent.update(rollout)
        self.assertIn("td_loss", metrics)
        self.assertIn("q_mean", metrics)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = str(Path(tmpdir) / "pqn.pt")
            agent.save(ckpt)
            adapter = PQNAdapter(ckpt, device="cpu")
            self.assertIsInstance(adapter, BaseAgent)
            self.assertEqual(len(adapter.select_action(obs_b[0])), 7)
            adapter.reset()

    def test_r2i_world_model_bc_and_adapter(self):
        """R2I: Selective SSM World Model, latent imagination, BC step, isolated eval state, BaseAgent adapter."""
        cfg = {
            "device": "cpu",
            "obs_shape": (64, 64, 3),
            "action_dim": 12,
            "d_model": 32,
            "ssm_layers": 1,
            "ssm_state_dim": 8,
            "stoch_dim": 4,
            "discrete_classes": 4,
            "units": 32,
            "imag_horizon": 4,
            "use_vector_obs": True,
            "vector_dim": 5,
        }
        agent = R2IAgent(cfg)
        batch = _make_seq_batch(batch_size=2, seq_len=6, action_dim=12, vector_dim=5)

        rl_metrics = agent.train_step(batch)
        for k in ("model_loss", "actor_loss", "value_loss", "dyn_loss"):
            self.assertIn(k, rl_metrics)

        bc_metrics = agent.train_bc_step(batch)
        self.assertIn("bc_loss", bc_metrics)
        self.assertTrue(0.0 <= bc_metrics["bc_accuracy"] <= 1.0)

        obs = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertTrue(0 <= agent.select_action(obs, eval_mode=True, is_first=True) < 12)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = str(Path(tmpdir) / "r2i.pt")
            agent.save(ckpt)
            adapter = R2IAdapter(ckpt, device="cpu")
            self.assertIsInstance(adapter, BaseAgent)
            self.assertEqual(len(adapter.select_action(obs)), 7)
            adapter.reset()

    def test_twister_transformer_ac_cpc_and_adapter(self):
        """TWISTER: Causal Transformer World Model + non-zero AC-CPC InfoNCE loss + BC + BaseAgent adapter."""
        cfg = {
            "device": "cpu",
            "obs_shape": (64, 64, 3),
            "action_dim": 12,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "max_context": 32,
            "context_window": 8,
            "stoch_dim": 4,
            "discrete_classes": 4,
            "cpc_horizon": 3,
            "units": 32,
            "imag_horizon": 4,
        }
        agent = TWISTERAgent(cfg)
        batch = _make_seq_batch(batch_size=2, seq_len=6, action_dim=12, vector_dim=0)

        rl_metrics = agent.train_step(batch)
        self.assertIn("ac_cpc_loss", rl_metrics)
        self.assertGreater(rl_metrics["ac_cpc_loss"], 0.0)
        self.assertIn("actor_loss", rl_metrics)

        bc_metrics = agent.train_bc_step(batch)
        self.assertIn("bc_loss", bc_metrics)

        obs = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertTrue(0 <= agent.select_action(obs, eval_mode=True, is_first=True) < 12)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = str(Path(tmpdir) / "twister.pt")
            agent.save(ckpt)
            adapter = TWISTERAdapter(ckpt, device="cpu")
            self.assertIsInstance(adapter, BaseAgent)
            self.assertEqual(len(adapter.select_action(obs)), 7)
            adapter.reset()

    def test_efficientzero_v2_mcts_consistency_and_adapter(self):
        """EfficientZero V2: Latent MCTS PUCT planning, K-step unroll + SimSiam consistency, BaseAgent adapter."""
        cfg = {
            "device": "cpu",
            "obs_shape": (64, 64, 3),
            "action_dim": 12,
            "latent_dim": 32,
            "simba_blocks": 1,
            "unroll_steps": 3,
            "td_steps": 3,
            "num_simulations": 6,
            "use_vector_obs": True,
            "vector_dim": 5,
        }
        agent = EfficientZeroV2Agent(cfg)
        obs = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        vec = np.random.rand(5).astype(np.float32)

        action, visit_probs, root_val = agent.plan(obs, eval_mode=False, vector=vec)
        self.assertTrue(0 <= action < 12)
        self.assertEqual(visit_probs.shape, (12,))
        self.assertAlmostEqual(float(visit_probs.sum()), 1.0, places=5)
        self.assertIsInstance(root_val, float)

        batch = _make_seq_batch(batch_size=2, seq_len=6, action_dim=12, vector_dim=5)
        batch["mcts_policy"] = torch.full((2, 6, 12), 1.0 / 12.0)
        metrics = agent.train_step(batch)
        for k in ("total_loss", "policy_loss", "value_loss", "reward_loss", "consistency_loss"):
            self.assertIn(k, metrics)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = str(Path(tmpdir) / "ezv2.pt")
            agent.save(ckpt)
            adapter = EfficientZeroV2Adapter(ckpt, device="cpu")
            self.assertIsInstance(adapter, BaseAgent)
            self.assertEqual(len(adapter.select_action(obs)), 7)
            adapter.reset()

    def test_all_top4_hydra_configs_compose(self):
        """Every new agent config and multimodal experiment composes cleanly under root configs/."""
        with initialize_config_dir(version_base=None, config_dir=str(CONFIGS_DIR)):
            for agent_name in ("mamba_ppo", "pqn", "r2i", "twister", "efficientzero_v2"):
                cfg = compose(config_name="config", overrides=[f"agent={agent_name}"])
                self.assertEqual(cfg.agent.name, agent_name)

            cfg_mm = compose(config_name="config", overrides=["+experiment=multimodal_deathmatch"])
            self.assertTrue(cfg_mm.agent.use_vector_obs)
            self.assertTrue(cfg_mm.agent.use_combat_actions)
            self.assertEqual(cfg_mm.agent.critic_warmup_steps, 250)


if __name__ == "__main__":
    unittest.main()
