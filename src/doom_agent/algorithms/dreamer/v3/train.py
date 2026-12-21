"""
Thin Hydra CLI entrypoint for DreamerV3 training.

Core responsibilities live in dedicated modules:
- `checkpoint_manager.py`: periodic (rotated) and best-model persistence
- `pretrainer.py`: supervised Behavior Cloning over offline expert replays
- `trainer.py`: multi-stage curriculum and pipelined collect/train loop
"""

import csv
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

# Allow importing nm512_dreamer from local directory
sys.path.append(str(Path(__file__).resolve().parent))

# Disable audio at OS level for headless servers
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["ALSOFT_DRIVERS"] = "null"

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

try:
    import wandb
except ImportError:
    wandb = None

from doom_agent.algorithms.dreamer.v3.agent import DreamerV3Agent
from doom_agent.algorithms.dreamer.v3.checkpoint_manager import CheckpointManager
from doom_agent.algorithms.dreamer.v3.curriculum import Curriculum, Stage
from doom_agent.algorithms.dreamer.v3.pretrainer import BehaviorCloningPretrainer
from doom_agent.algorithms.dreamer.v3.replay_buffer import ReplayBuffer
from doom_agent.algorithms.dreamer.v3.trainer import (
    DreamerV3Trainer,
    flip_actions,
    format_time,
    get_action_set,
    make_env,
)
from doom_agent.core.seeding import seed_everything
from doom_agent.paths import ARTIFACTS_DIR, CONFIGS_DIR

__all__ = ["train_hydra", "flip_actions", "format_time", "get_action_set", "make_env"]


def _build_curriculum(cfg: DictConfig) -> Curriculum:
    stages = []
    for s_cfg in cfg.scenario.curriculum.stages:
        s_dict = dict(s_cfg)
        if not cfg.agent.get("reward_shaping", True):
            s_dict["health_penalty"] = 0.0
            s_dict["ammo_penalty"] = 0.0
            s_dict["movement_reward"] = 0.0
            s_dict["living_reward"] = 0.0
        stages.append(Stage(**s_dict))

    return Curriculum(
        name=cfg.scenario.name,
        scenario=cfg.scenario.scenario_name + ".cfg",
        stages=stages,
    )


def _resolve_output_dirs(cfg: DictConfig, run_id: str) -> tuple[Path, Path]:
    h_cfg = HydraConfig.get()
    if h_cfg and h_cfg.runtime.output_dir:
        log_dir = Path(h_cfg.runtime.output_dir)
        ckpt_dir = log_dir / "checkpoints"
        if log_dir != Path.cwd():
            print(f"Hydra-managed directory detected: {log_dir}")
    else:
        base_dir = ARTIFACTS_DIR / "dreamer_v3"
        log_dir = base_dir / "runs" / cfg.scenario.name / run_id
        ckpt_dir = base_dir / "checkpoints" / cfg.scenario.name / run_id

    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return log_dir, ckpt_dir


def _save_run_metadata(run_id: str, cfg: DictConfig, curriculum: Curriculum, log_dir: Path) -> None:
    config_payload = {
        "cfg": OmegaConf.to_container(cfg, resolve=True),
        "curriculum": {
            "name": curriculum.name,
            "scenario": curriculum.scenario,
            "stages": [asdict(s) for s in curriculum.stages],
        },
        "timestamp": datetime.now().isoformat(),
    }
    with open(log_dir / "config.json", "w") as f:
        json.dump(config_payload, f, indent=4)

    manifest_path = log_dir.parent.parent / "experiments_manifest.csv"
    file_exists = manifest_path.exists()
    with open(manifest_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["RunID", "Date", "Scenario", "Curriculum", "Policy", "Model", "LogDir"])
        writer.writerow([
            run_id,
            datetime.now().isoformat(),
            cfg.scenario.name,
            curriculum.name,
            "DreamerV3",
            "RSSM",
            str(log_dir),
        ])


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name="config")
def train_hydra(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))

    curriculum = _build_curriculum(cfg)
    actions = get_action_set(
        cfg.scenario.name,
        use_combat_actions=bool(cfg.agent.get("use_combat_actions", False)),
    )
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "_dreamer"
    log_dir, ckpt_dir = _resolve_output_dirs(cfg, run_id)
    _save_run_metadata(run_id, cfg, curriculum, log_dir)

    if wandb and cfg.wandb.enabled:
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            group=cfg.wandb.group,
            name=cfg.wandb.name or run_id,
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=cfg.wandb.mode,
        )

    print(f"Starting Dreamer V3 Training: {curriculum.name} ({len(curriculum.stages)} stages)")
    print(f"Device: {cfg.device}")
    if cfg.device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    agent_config = OmegaConf.to_container(cfg.agent, resolve=True)
    agent_config["num_actions"] = len(actions)
    agent_config["action_dim"] = len(actions)

    print("\n--- Active Configuration ---")
    print(f"  Parallel Envs (n_envs): {cfg.agent.n_envs}")
    print(f"  Batch Size: {cfg.agent.batch_size}")
    print(f"  Batch Length: {cfg.agent.batch_length}")
    print(f"  Train Every: {cfg.agent.train_every}")
    print(f"  Torch Compile: {cfg.agent.get('compile', False)}")
    print(f"  Precision: {cfg.agent.get('precision', 32)}")
    print("----------------------------\n")

    agent = DreamerV3Agent(agent_config, run_dir=log_dir)
    if cfg.resume:
        print(f"Loading checkpoint from: {cfg.resume}")
        agent.load(cfg.resume)

    vector_dim = int(cfg.agent.get("vector_dim", 5)) if cfg.agent.get("use_vector_obs", False) else 0
    replay_buffer = ReplayBuffer(
        capacity=cfg.agent.get("buffer_capacity", 1_000_000),
        sequence_length=agent_config["batch_length"],
        obs_shape=tuple(agent_config["obs_shape"]),
        n_envs=cfg.agent.n_envs,
        vector_dim=vector_dim,
    )

    checkpoint_manager = CheckpointManager(
        ckpt_dir=ckpt_dir,
        run_id=run_id,
        interval_steps=cfg.agent.get("checkpoint_interval", 50_000),
        keep_last_k=cfg.agent.get("keep_last_checkpoints", 3),
        upload_wandb_artifacts=bool(cfg.wandb.enabled and cfg.wandb.save_artifacts),
    )

    if cfg.agent.get("pretrain_bc", False) and cfg.agent.get("pretrain_bc_path") and cfg.agent.get("pretrain_steps", 0) > 0:
        try:
            pretrainer = BehaviorCloningPretrainer(
                agent=agent,
                action_table=actions,
                batch_size=cfg.agent.batch_size,
                seq_length=cfg.agent.batch_length,
            )
            pretrainer.run(
                data_dir=cfg.agent.pretrain_bc_path,
                steps=cfg.agent.pretrain_steps,
                checkpoint_manager=checkpoint_manager,
            )
        except Exception as e:
            print(f"❌ Pre-training failed: {e}")
            import traceback
            traceback.print_exc()

    trainer = DreamerV3Trainer(
        cfg=cfg,
        agent=agent,
        replay_buffer=replay_buffer,
        curriculum=curriculum,
        actions=actions,
        log_dir=log_dir,
        ckpt_dir=ckpt_dir,
        checkpoint_manager=checkpoint_manager,
    )
    trainer.run()

    if wandb and cfg.wandb.enabled:
        wandb.finish()
    print("Training Complete.")


if __name__ == "__main__":
    train_hydra()
