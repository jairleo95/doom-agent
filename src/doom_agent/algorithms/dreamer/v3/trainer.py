"""
DreamerV3 curriculum trainer decoupled from CLI / Hydra bootstrapping (SRP).
"""

import time
from functools import partial
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from doom_agent.algorithms.dreamer.v3.callbacks import (
    EvalCallback,
    ImaginationVideoCallback,
    MetricsCallback,
    VideoRecorderCallback,
)
from doom_agent.algorithms.dreamer.v3.checkpoint_manager import CheckpointManager
from doom_agent.algorithms.dreamer.v3.curriculum import Curriculum, Stage
from doom_agent.algorithms.dreamer.v3.doom_envs import (
    DoomDreamerEnv,
    combat_actions,
    deadly_corridor_actions,
    defend_actions,
    universal_actions,
)
from doom_agent.algorithms.dreamer.v3.parallel_fix import Damy, Parallel
from doom_agent.common.actions import build_horizontal_flip_map


def get_action_set(scenario: str, use_combat_actions: bool = False) -> List[List[int]]:
    """Return the discrete action table for a given scenario name."""
    if "deathmatch" in scenario:
        return combat_actions() if use_combat_actions else universal_actions()
    if scenario == "deadly_corridor":
        return deadly_corridor_actions()
    if scenario == "defend_the_center":
        return defend_actions()
    return combat_actions() if use_combat_actions else universal_actions()


def flip_actions(actions_tensor: torch.Tensor, action_table=None) -> torch.Tensor:
    """Flip discrete action indices for horizontal frame symmetry."""
    flip_map = build_horizontal_flip_map(action_table)
    if not flip_map:
        return actions_tensor

    max_act = int(actions_tensor.max().item()) if actions_tensor.numel() > 0 else 0
    table_size = max(max_act + 1, max(flip_map.keys()) + 1, max(flip_map.values()) + 1)
    lookup = torch.arange(table_size, device=actions_tensor.device)
    for src_idx, dst_idx in flip_map.items():
        lookup[src_idx] = dst_idx
    return lookup[actions_tensor]


def format_time(seconds: Optional[float]) -> str:
    """Format duration in seconds as HH:MM:SS."""
    if seconds is None or seconds < 0:
        return "N/A"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def make_env(
    idx: int,
    scenario_cfg: str,
    actions: Sequence[Sequence[int]],
    stage_config: Stage,
    obs_shape: Tuple[int, int, int] = (64, 64, 3),
    visualize: bool = False,
) -> DoomDreamerEnv:
    """Top-level factory required for `spawn` multiprocessing pickling."""
    return DoomDreamerEnv(
        scenario=scenario_cfg,
        actions=actions,
        frame_skip=stage_config.frame_skip,
        window_visible=visualize if (visualize and idx == 0) else False,
        doom_skill=stage_config.doom_skill,
        living_reward=stage_config.living_reward,
        health_penalty=stage_config.health_penalty,
        ammo_penalty=stage_config.ammo_penalty,
        frag_bonus=stage_config.frag_bonus,
        movement_reward=getattr(stage_config, "movement_reward", 0.0),
        obs_shape=tuple(obs_shape),
    )


def _normalize_step_info(info: Optional[dict], env) -> dict:
    """Extract scalar gameplay fields safely from either local or Parallel envs."""
    if info is None:
        info = {
            "frags": getattr(env, "last_frag_count", 0),
            "health": getattr(env, "last_health", 0),
            "ammo": getattr(env, "last_ammo", 0),
        }
    for key in ("frags", "health", "ammo", "ammo_consumed"):
        if callable(info.get(key)):
            info[key] = info[key]()
    return info


class DreamerV3Trainer:
    """Orchestrates multi-stage curriculum training with pipelined CPU/GPU execution."""

    def __init__(
        self,
        cfg,
        agent,
        replay_buffer,
        curriculum: Curriculum,
        actions: Sequence[Sequence[int]],
        log_dir: Path,
        ckpt_dir: Path,
        checkpoint_manager: CheckpointManager,
    ):
        self.cfg = cfg
        self.agent = agent
        self.replay_buffer = replay_buffer
        self.curriculum = curriculum
        self.actions = list(actions)
        self.log_dir = Path(log_dir)
        self.ckpt_dir = Path(ckpt_dir)
        self.video_dir = self.ckpt_dir / "videos"
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_manager = checkpoint_manager

        self.obs_shape = tuple(cfg.agent.obs_shape)
        self.n_envs = int(cfg.agent.n_envs)
        self.critic_warmup_steps = int(cfg.agent.get("critic_warmup_steps", 0))
        self.total_curriculum_steps = sum(s.timesteps for s in curriculum.stages)
        self.global_step = 0
        self._train_updates = 0

    def run(self) -> None:
        """Execute all curriculum stages starting from `cfg.start_stage`."""
        for idx, stage in enumerate(self.curriculum.stages):
            if idx < self.cfg.start_stage:
                print(f"Skipping Stage {idx}: {stage.name}")
                continue
            self._run_stage(idx, stage)

    def _create_stage_envs(self, stage: Stage):
        scenario_cfg = stage.scenario or self.curriculum.scenario
        if self.n_envs > 1:
            print(f"Initializing {self.n_envs} parallel environments...")
            train_envs = [
                Parallel(
                    partial(
                        make_env,
                        i,
                        scenario_cfg,
                        self.actions,
                        stage,
                        self.obs_shape,
                        self.cfg.visualize,
                    ),
                    "process",
                )
                for i in range(self.n_envs)
            ]
        else:
            print("Initializing single environment (Check hardware config if unexpected!)")
            train_envs = [
                Damy(make_env(0, scenario_cfg, self.actions, stage, self.obs_shape, self.cfg.visualize))
            ]

        eval_env = make_env(0, scenario_cfg, self.actions, stage, self.obs_shape, visualize=False)
        return train_envs, eval_env

    def _create_stage_callbacks(self, stage: Stage, eval_env):
        metrics_cb = MetricsCallback(log_path=str(self.log_dir / stage.name), name="metrics")
        video_cb = VideoRecorderCallback(
            eval_env=eval_env,
            agent=self.agent,
            save_path=str(self.video_dir / stage.name),
            name_prefix=f"dreamer_{stage.name}",
            render_freq=self.cfg.video_freq,
            n_eval_episodes=1,
            deterministic=True,
        )
        eval_cb = EvalCallback(
            eval_env=eval_env,
            agent=self.agent,
            eval_freq=10,
            n_eval_episodes=3,
            callback_on_new_best=video_cb.record_video,
        )
        imag_cb = ImaginationVideoCallback(
            agent=self.agent,
            log_dir=self.log_dir / stage.name,
            render_freq=self.cfg.video_freq or 1000,
        )
        return metrics_cb, video_cb, eval_cb, imag_cb

    def _prefill_buffer(self, train_envs) -> None:
        prefill_steps = int(self.cfg.agent.prefill_steps)
        print(f"Prefilling buffer with {prefill_steps} steps...")
        obs_list = [e.reset()() for e in train_envs]
        self.agent.reset_state()
        is_first_list = [True] * self.n_envs

        steps_done = 0
        while steps_done < prefill_steps:
            actions_vec = [np.random.randint(0, len(self.actions)) for _ in range(self.n_envs)]
            step_results = [e.step(a)() for e, a in zip(train_envs, actions_vec)]

            for i, (next_obs, reward, done, info) in enumerate(step_results):
                vec = info.get("vector") if isinstance(info, dict) else None
                self.replay_buffer.add(
                    obs_list[i],
                    actions_vec[i],
                    reward,
                    float(done),
                    is_first_list[i],
                    env_idx=i,
                    vector=vec,
                )
                obs_list[i] = train_envs[i].reset()() if done else next_obs
                is_first_list[i] = bool(done)

            steps_done += self.n_envs
            if steps_done % 1000 == 0:
                print(f"Prefilled {steps_done}/{prefill_steps} steps...")

        self.agent.reset_state()

    def _select_actions_vec(self, obs_list, is_first_list):
        obs_batch = np.stack(obs_list)
        actions_vec = self.agent.select_action(obs_batch, is_first=is_first_list)
        return [actions_vec] if self.n_envs == 1 else actions_vec

    def _run_training_updates(
        self,
        num_batches: int,
        metrics_cb: MetricsCallback,
        imag_cb: ImaginationVideoCallback,
        last_imag_log_step: int,
        first_train: bool,
    ) -> Tuple[int, bool]:
        use_symmetry = bool(self.cfg.agent.get("symmetry", True))
        for _ in range(num_batches):
            do_flip = (np.random.random() < 0.5) if use_symmetry else False
            batch = self.replay_buffer.sample(self.cfg.agent.batch_size, horizontal_flip=do_flip)
            if not batch:
                continue

            if do_flip:
                batch["action"] = flip_actions(batch["action"], action_table=self.actions)
            freeze_actor = self._train_updates < self.critic_warmup_steps
            if freeze_actor and hasattr(self.agent, "train_critic_warmup_step"):
                train_metrics = self.agent.train_critic_warmup_step(batch)
            else:
                train_metrics = self.agent.train_step(batch)
            self._train_updates += 1

            if imag_cb and self.global_step >= last_imag_log_step + imag_cb.render_freq:
                imag_cb.record_imagination(self.global_step, batch)
                last_imag_log_step = self.global_step

            if first_train:
                print("First training completed!", flush=True)
                first_train = False

            if train_metrics:
                metrics_cb.log_training(self.global_step, **train_metrics)

        return last_imag_log_step, first_train

    def _run_stage(self, idx: int, stage: Stage) -> None:
        print(f"\n=== Running Stage {idx}: {stage.name} ===")
        print(
            f"Config: Skill={stage.doom_skill}, Reward={stage.living_reward}, "
            f"Timesteps={stage.timesteps}"
        )

        train_envs, eval_env = self._create_stage_envs(stage)
        metrics_cb, video_cb, eval_cb, imag_cb = self._create_stage_callbacks(stage, eval_env)

        try:
            if idx == 0 and not self.cfg.resume and self.global_step == 0:
                self._prefill_buffer(train_envs)

            self._run_stage_loop(stage, train_envs, metrics_cb, video_cb, eval_cb, imag_cb)
            self.checkpoint_manager.save_stage_final(self.agent, stage.name)
            print(f"Stage {stage.name} Complete.")
        finally:
            for env in train_envs:
                env.close()
            eval_env.close()
            metrics_cb.save()
            metrics_cb.close()
            imag_cb.close()

    def _run_stage_loop(
        self,
        stage: Stage,
        train_envs,
        metrics_cb: MetricsCallback,
        video_cb: VideoRecorderCallback,
        eval_cb: EvalCallback,
        imag_cb: ImaginationVideoCallback,
    ) -> None:
        stage_step = 0
        obs_list = [e.reset()() for e in train_envs]
        self.agent.reset_state()
        is_first_list = [True] * self.n_envs

        episode_count = 0
        env_ep_rewards = [0.0] * self.n_envs
        env_ep_lengths = [0] * self.n_envs
        env_ep_starts = [time.time()] * self.n_envs

        last_log_time = time.time()
        last_log_step = self.global_step
        last_imag_log_step = self.global_step
        last_eval_time = time.time()
        last_eval_step = self.global_step
        ema_fps = None
        train_counter = 0
        first_train = True
        self.checkpoint_manager.sync_step(self.global_step)

        print("Main pipelined training loop started. Logging every 100 steps.")
        actions_vec = self._select_actions_vec(obs_list, is_first_list)
        step_futures = [e.step(a) for e, a in zip(train_envs, actions_vec)]

        min_buffer_size = self.cfg.agent.batch_size * self.cfg.agent.batch_length

        while stage_step < stage.timesteps:
            # 1. Overlap GPU training updates with in-flight CPU environment steps
            if train_counter >= self.cfg.agent.train_every and len(self.replay_buffer) > min_buffer_size:
                if first_train:
                    print("First training step started (Benchmarking)...", flush=True)
                num_batches = (train_counter // self.cfg.agent.train_every) * self.cfg.agent.train_steps
                train_counter %= self.cfg.agent.train_every
                last_imag_log_step, first_train = self._run_training_updates(
                    num_batches, metrics_cb, imag_cb, last_imag_log_step, first_train
                )

            # 2. Collect results from in-flight environment steps
            step_results = [f() for f in step_futures]
            stage_completed = False

            for i, (next_obs, reward, done, info) in enumerate(step_results):
                vec = info.get("vector") if isinstance(info, dict) else None
                self.replay_buffer.add(
                    obs_list[i],
                    actions_vec[i],
                    reward,
                    float(done),
                    is_first_list[i],
                    env_idx=i,
                    vector=vec,
                )
                env_ep_rewards[i] += reward
                env_ep_lengths[i] += 1
                obs_list[i] = next_obs
                is_first_list[i] = bool(done)

                if not done:
                    continue

                episode_count += 1
                ep_duration = time.time() - env_ep_starts[i]
                clean_info = _normalize_step_info(info, train_envs[i])
                metrics_cb.log_episode(
                    episode_count,
                    env_ep_rewards[i],
                    env_ep_lengths[i],
                    ep_duration,
                    step=self.global_step,
                    info=clean_info,
                )

                if eval_cb.should_evaluate(episode_count):
                    eval_results = eval_cb.evaluate(self.global_step)
                    now = time.time()
                    lap_time = now - last_eval_time
                    lap_steps = self.global_step - last_eval_step
                    if lap_time > 0:
                        stable_fps = lap_steps / lap_time
                        ema_fps = stable_fps if ema_fps is None else 0.3 * stable_fps + 0.7 * ema_fps
                        eta_str = format_time((self.total_curriculum_steps - self.global_step) / ema_fps)
                        print(f"  Lap Stats: FPS={stable_fps:.2f}, EMA FPS={ema_fps:.2f}, ETA={eta_str}")
                    last_eval_time, last_eval_step = now, self.global_step

                    metrics_cb.log_training(
                        self.global_step,
                        eval_mean_reward=eval_results["mean_reward"],
                        eval_mean_length=eval_results["mean_length"],
                    )
                    self.checkpoint_manager.maybe_save_best(self.agent, eval_results["mean_reward"])

                    if stage.target_reward is not None and eval_results["mean_reward"] >= stage.target_reward:
                        skipped = max(0, stage.timesteps - stage_step)
                        self.total_curriculum_steps -= skipped
                        print(
                            f"\n>>> DYNAMIC TRANSITION! Reward {eval_results['mean_reward']:.1f} "
                            f">= Target {stage.target_reward:.1f}. Skipping ~{skipped} steps."
                        )
                        stage_completed = True

                obs_list[i] = train_envs[i].reset()()
                is_first_list[i] = True
                env_ep_rewards[i] = 0.0
                env_ep_lengths[i] = 0
                env_ep_starts[i] = time.time()

            if stage_completed:
                break

            # 3. Launch next async collection cycle
            stage_step += self.n_envs
            self.global_step += self.n_envs
            train_counter += self.n_envs
            actions_vec = self._select_actions_vec(obs_list, is_first_list)
            step_futures = [e.step(a) for e, a in zip(train_envs, actions_vec)]

            # 4. Periodic logging, video recording, and rotated checkpointing
            if self.global_step >= last_log_step + 100:
                now = time.time()
                dt = now - last_log_time
                fps = (self.global_step - last_log_step) / dt if dt > 0 else 0.0
                pct = (stage_step / stage.timesteps) * 100.0
                print(f"[{stage.name}] Step {stage_step}/{stage.timesteps} ({pct:.1f}%) - FPS: {fps:.2f}")
                metrics_cb.log_training(self.global_step, fps=fps)
                last_log_time, last_log_step = now, self.global_step

            if video_cb.should_record(self.global_step):
                video_cb.record_video(suffix=f"_step_{self.global_step}")

            self.checkpoint_manager.maybe_save_periodic(self.agent, stage.name, self.global_step)

