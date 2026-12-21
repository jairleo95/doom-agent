"""Hydra training entrypoint for TWISTER reusing ReplayBuffer, BC Pretrainer, and DreamerV3Trainer."""

import os
from datetime import datetime
from pathlib import Path

os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["ALSOFT_DRIVERS"] = "null"

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from doom_agent.algorithms.dreamer.v3.checkpoint_manager import CheckpointManager
from doom_agent.algorithms.dreamer.v3.curriculum import Curriculum, Stage
from doom_agent.algorithms.dreamer.v3.pretrainer import BehaviorCloningPretrainer
from doom_agent.algorithms.dreamer.v3.replay_buffer import ReplayBuffer
from doom_agent.algorithms.dreamer.v3.trainer import DreamerV3Trainer, get_action_set
from doom_agent.algorithms.twister.agent import TWISTERAgent
from doom_agent.core.seeding import seed_everything
from doom_agent.paths import ARTIFACTS_DIR, CONFIGS_DIR


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name="config")
def train_twister(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))
    stages = [Stage(**dict(s)) for s in cfg.scenario.curriculum.stages]
    curriculum = Curriculum(cfg.scenario.name, cfg.scenario.scenario_name + ".cfg", stages)
    actions = get_action_set(cfg.scenario.name, bool(cfg.agent.get("use_combat_actions", False)))

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "_twister"
    h_cfg = HydraConfig.get()
    log_dir = Path(h_cfg.runtime.output_dir) if (h_cfg and h_cfg.runtime.output_dir) else (ARTIFACTS_DIR / "twister" / "runs" / run_id)
    ckpt_dir = log_dir / "checkpoints"
    log_dir.mkdir(parents=True, exist_ok=True)

    agent_cfg = OmegaConf.to_container(cfg.agent, resolve=True)
    agent_cfg["action_dim"] = len(actions)
    agent = TWISTERAgent(agent_cfg, run_dir=log_dir)
    if cfg.resume:
        agent.load(cfg.resume)

    vector_dim = int(cfg.agent.get("vector_dim", 5)) if cfg.agent.get("use_vector_obs", False) else 0
    replay_buffer = ReplayBuffer(
        capacity=cfg.agent.get("buffer_capacity", 500_000),
        sequence_length=int(cfg.agent.batch_length),
        obs_shape=tuple(cfg.agent.obs_shape),
        n_envs=int(cfg.agent.n_envs),
        vector_dim=vector_dim,
    )
    ckpt_mgr = CheckpointManager(ckpt_dir=ckpt_dir, run_id=run_id)

    if cfg.agent.get("pretrain_bc", False) and cfg.agent.get("pretrain_steps", 0) > 0:
        pretrainer = BehaviorCloningPretrainer(
            agent=agent,
            action_table=actions,
            batch_size=int(cfg.agent.batch_size),
            seq_length=int(cfg.agent.batch_length),
        )
        pretrainer.run(cfg.agent.pretrain_bc_path, int(cfg.agent.pretrain_steps), checkpoint_manager=ckpt_mgr)

    trainer = DreamerV3Trainer(
        cfg=cfg,
        agent=agent,
        replay_buffer=replay_buffer,
        curriculum=curriculum,
        actions=actions,
        log_dir=log_dir,
        ckpt_dir=ckpt_dir,
        checkpoint_manager=ckpt_mgr,
    )
    trainer.run()


if __name__ == "__main__":
    train_twister()
