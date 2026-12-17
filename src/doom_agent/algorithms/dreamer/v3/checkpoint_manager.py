"""Checkpoint persistence, automatic rotation, and optional W&B artifact uploads."""

from collections import deque
from pathlib import Path
from typing import Dict, Optional

try:
    import wandb
except ImportError:
    wandb = None


class CheckpointManager:
    """Manages periodic (rotated), best-eval, pretrained, and stage-final checkpoints."""

    def __init__(
        self,
        ckpt_dir: Path,
        run_id: str,
        interval_steps: int = 50_000,
        keep_last_k: int = 3,
        upload_wandb_artifacts: bool = False,
    ):
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.interval_steps = int(interval_steps)
        self.keep_last_k = max(1, int(keep_last_k))
        self.upload_wandb_artifacts = bool(upload_wandb_artifacts)

        self.best_eval_reward = -float("inf")
        self._last_save_step = 0
        self._stage_history: Dict[str, deque] = {}

    def sync_step(self, global_step: int) -> None:
        self._last_save_step = int(global_step)

    def _stage_dir(self, stage_name: str) -> Path:
        stage_path = self.ckpt_dir / stage_name
        stage_path.mkdir(parents=True, exist_ok=True)
        return stage_path

    def _upload_artifact(self, file_path: Path, name: str, artifact_type: str = "model") -> None:
        if not self.upload_wandb_artifacts or not (wandb and wandb.run):
            return
        artifact = wandb.Artifact(name=name, type=artifact_type)
        artifact.add_file(str(file_path))
        wandb.log_artifact(artifact)
        print(f"Uploaded W&B Artifact: {name}")

    def maybe_save_periodic(self, agent, stage_name: str, global_step: int) -> Optional[Path]:
        """Save a periodic checkpoint once `interval_steps` have elapsed, rotating old files."""
        if self.interval_steps <= 0:
            return None
        if global_step < self._last_save_step + self.interval_steps:
            return None

        save_path = self._stage_dir(stage_name) / f"dreamer_{stage_name}_{global_step}.pt"
        agent.save(str(save_path))
        self._last_save_step = global_step

        history = self._stage_history.setdefault(stage_name, deque())
        history.append(save_path)
        while len(history) > self.keep_last_k:
            stale_path = history.popleft()
            if stale_path.exists():
                stale_path.unlink()

        return save_path

    def maybe_save_best(self, agent, eval_reward: float) -> Optional[Path]:
        """Persist `best_model.pt` whenever a new best evaluation reward is reached."""
        if eval_reward <= self.best_eval_reward:
            return None

        self.best_eval_reward = float(eval_reward)
        best_path = self.ckpt_dir / "best_model.pt"
        agent.save(str(best_path))
        self._upload_artifact(best_path, f"{self.run_id}_best_model")
        return best_path

    def save_pretrained(self, agent) -> Path:
        path = self.ckpt_dir / "pretrained_bc.pt"
        agent.save(str(path))
        return path

    def save_stage_final(self, agent, stage_name: str) -> Path:
        path = self._stage_dir(stage_name) / f"dreamer_{stage_name}_final.pt"
        agent.save(str(path))
        return path

