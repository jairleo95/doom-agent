"""Hydra training entrypoint for PQN + V-SimBa on ViZDoom."""

import os
import time
from datetime import datetime
from functools import partial
from pathlib import Path

os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["ALSOFT_DRIVERS"] = "null"

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from doom_agent.algorithms.dreamer.v3.callbacks import EvalCallback, MetricsCallback
from doom_agent.algorithms.dreamer.v3.checkpoint_manager import CheckpointManager
from doom_agent.algorithms.dreamer.v3.curriculum import Curriculum, Stage
from doom_agent.algorithms.dreamer.v3.parallel_fix import Damy, Parallel
from doom_agent.algorithms.dreamer.v3.trainer import get_action_set, make_env
from doom_agent.algorithms.pqn.agent import PQNAgent
from doom_agent.core.seeding import seed_everything
from doom_agent.paths import ARTIFACTS_DIR, CONFIGS_DIR


def _collect_pqn_rollout(envs, agent: PQNAgent, obs_list, is_first_list, rollout_steps: int, use_vec: bool):
    n_envs = len(envs)
    obs_buf, act_buf, rew_buf, done_buf, first_buf = [], [], [], [], []
    vec_buf = [] if use_vec else None
    curr_vecs = [None] * n_envs

    for _ in range(rollout_steps):
        obs_batch = np.stack(obs_list)
        vec_batch = np.stack(curr_vecs) if (use_vec and curr_vecs[0] is not None) else None
        actions = agent.select_action(obs_batch, eval_mode=False, is_first=is_first_list, vector=vec_batch)
        if n_envs == 1:
            actions = np.array([actions])

        futures = [e.step(int(a)) for e, a in zip(envs, actions)]
        results = [f() for f in futures]

        obs_buf.append(obs_batch)
        act_buf.append(actions)
        first_buf.append(np.array(is_first_list, dtype=np.float32))
        if use_vec:
            vec_buf.append(
                np.stack([r[3].get("vector", np.zeros(agent.vector_dim, dtype=np.float32)) for r in results])
            )

        step_rewards = np.zeros(n_envs, dtype=np.float32)
        step_dones = np.zeros(n_envs, dtype=np.float32)
        for i, (next_obs, reward, done, info) in enumerate(results):
            step_rewards[i] = reward
            step_dones[i] = float(done)
            curr_vecs[i] = info.get("vector") if isinstance(info, dict) else None
            if done:
                obs_list[i] = envs[i].reset()()
                is_first_list[i] = True
            else:
                obs_list[i] = next_obs
                is_first_list[i] = False

        rew_buf.append(step_rewards)
        done_buf.append(step_dones)

    rollout = {
        "obs": torch.as_tensor(np.swapaxes(np.stack(obs_buf), 0, 1), dtype=torch.uint8),
        "action": torch.as_tensor(np.swapaxes(np.stack(act_buf), 0, 1), dtype=torch.long),
        "reward": torch.as_tensor(np.swapaxes(np.stack(rew_buf), 0, 1), dtype=torch.float32),
        "done": torch.as_tensor(np.swapaxes(np.stack(done_buf), 0, 1), dtype=torch.float32),
        "is_first": torch.as_tensor(np.swapaxes(np.stack(first_buf), 0, 1), dtype=torch.float32),
        "next_obs": torch.as_tensor(np.stack(obs_list), dtype=torch.uint8),
    }
    if use_vec and vec_buf:
        rollout["vector"] = torch.as_tensor(np.swapaxes(np.stack(vec_buf), 0, 1), dtype=torch.float32)
        rollout["next_vector"] = torch.as_tensor(
            np.stack([v if v is not None else np.zeros(agent.vector_dim, dtype=np.float32) for v in curr_vecs]),
            dtype=torch.float32,
        )
    return rollout


@hydra.main(version_base=None, config_path=str(CONFIGS_DIR), config_name="config")
def train_pqn(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))
    stages = [Stage(**dict(s)) for s in cfg.scenario.curriculum.stages]
    curriculum = Curriculum(cfg.scenario.name, cfg.scenario.scenario_name + ".cfg", stages)
    actions = get_action_set(cfg.scenario.name, bool(cfg.agent.get("use_combat_actions", False)))

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "_pqn"
    h_cfg = HydraConfig.get()
    log_dir = Path(h_cfg.runtime.output_dir) if (h_cfg and h_cfg.runtime.output_dir) else (ARTIFACTS_DIR / "pqn" / "runs" / run_id)
    ckpt_dir = log_dir / "checkpoints"
    log_dir.mkdir(parents=True, exist_ok=True)

    agent_cfg = OmegaConf.to_container(cfg.agent, resolve=True)
    agent_cfg["action_dim"] = len(actions)
    agent = PQNAgent(agent_cfg)
    if cfg.resume:
        agent.load(cfg.resume)

    ckpt_mgr = CheckpointManager(ckpt_dir=ckpt_dir, run_id=run_id)
    n_envs = int(cfg.agent.get("n_envs", 16))
    rollout_steps = int(cfg.agent.get("rollout_steps", 32))
    obs_shape = tuple(cfg.agent.get("obs_shape", (64, 64, 3)))
    global_step = 0

    for idx, stage in enumerate(curriculum.stages):
        if idx < cfg.start_stage:
            continue
        scenario_cfg = stage.scenario or curriculum.scenario
        train_envs = (
            [Parallel(partial(make_env, i, scenario_cfg, actions, stage, obs_shape, cfg.visualize), "process") for i in range(n_envs)]
            if n_envs > 1
            else [Damy(make_env(0, scenario_cfg, actions, stage, obs_shape, cfg.visualize))]
        )
        eval_env = make_env(0, scenario_cfg, actions, stage, obs_shape, visualize=False)
        metrics_cb = MetricsCallback(log_path=str(log_dir / stage.name))
        eval_cb = EvalCallback(eval_env=eval_env, agent=agent, eval_freq=10, n_eval_episodes=3)

        try:
            obs_list = [e.reset()() for e in train_envs]
            is_first_list = [True] * n_envs
            agent.reset_state()
            stage_step = 0
            update_count = 0

            while stage_step < stage.timesteps:
                t0 = time.time()
                rollout = _collect_pqn_rollout(
                    train_envs, agent, obs_list, is_first_list, rollout_steps, bool(agent.vector_dim > 0)
                )
                metrics = agent.update(rollout)
                steps_batch = n_envs * rollout_steps
                stage_step += steps_batch
                global_step += steps_batch
                update_count += 1

                metrics["fps"] = steps_batch / max(time.time() - t0, 1e-6)
                metrics_cb.log_training(global_step, **metrics)
                ckpt_mgr.maybe_save_periodic(agent, stage.name, global_step)

                if update_count % 10 == 0:
                    eval_res = eval_cb.evaluate(global_step)
                    metrics_cb.log_training(global_step, eval_mean_reward=eval_res["mean_reward"])
                    ckpt_mgr.maybe_save_best(agent, eval_res["mean_reward"])
                    if stage.target_reward is not None and eval_res["mean_reward"] >= stage.target_reward:
                        break

            ckpt_mgr.save_stage_final(agent, stage.name)
        finally:
            for e in train_envs:
                e.close()
            eval_env.close()
            metrics_cb.save()
            metrics_cb.close()


if __name__ == "__main__":
    train_pqn()
