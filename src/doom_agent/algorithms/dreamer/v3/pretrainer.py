"""Supervised Behavior Cloning pre-trainer for DreamerV3."""

from typing import Optional, Sequence

from torch.utils.data import DataLoader

from doom_agent.algorithms.dreamer.v3.checkpoint_manager import CheckpointManager
from doom_agent.data.dataset import OfflineDoomDataset


class BehaviorCloningPretrainer:
    """Runs offline World Model + supervised Actor pre-training from expert `.npz` replays."""

    def __init__(
        self,
        agent,
        action_table: Sequence[Sequence[int]],
        batch_size: int,
        seq_length: int,
        num_workers: int = 2,
        log_interval: int = 100,
    ):
        self.agent = agent
        self.action_table = list(action_table)
        self.batch_size = int(batch_size)
        self.seq_length = int(seq_length)
        self.num_workers = int(num_workers)
        self.log_interval = max(1, int(log_interval))

    def _build_loader(self, data_dir: str) -> tuple[OfflineDoomDataset, DataLoader]:
        dataset = OfflineDoomDataset(
            data_dir=data_dir,
            seq_length=self.seq_length,
            action_dim=len(self.action_table),
            action_table=self.action_table,
        )
        loader_kwargs = {"batch_size": self.batch_size, "num_workers": self.num_workers}
        if self.num_workers > 0:
            loader_kwargs["prefetch_factor"] = 2
        return dataset, DataLoader(dataset, **loader_kwargs)

    def run(
        self,
        data_dir: str,
        steps: int,
        checkpoint_manager: Optional[CheckpointManager] = None,
    ) -> dict:
        """Execute `steps` supervised BC updates and return the last metrics dict."""
        if steps <= 0:
            return {}

        print(f"\n🔄 Starting Pre-training (BC) on {data_dir}")
        print(f"   Steps: {steps}, Batch: {self.batch_size}")

        dataset, loader = self._build_loader(data_dir)
        print(f"   Dataset size: {len(dataset)} sequences (approx)")

        bc_iter = iter(loader)
        last_metrics = {}
        for step in range(steps):
            try:
                batch = next(bc_iter)
            except StopIteration:
                bc_iter = iter(loader)
                batch = next(bc_iter)

            last_metrics = self.agent.train_bc_step(batch)
            if step % self.log_interval == 0:
                print(
                    f"   [Pretrain] Step {step}/{steps} | "
                    f"Total Loss: {last_metrics.get('total_loss', 0.0):.4f} | "
                    f"BC Loss: {last_metrics.get('bc_loss', 0.0):.4f} | "
                    f"BC Acc: {last_metrics.get('bc_accuracy', 0.0):.2%}"
                )

        print("✅ Pre-training Complete. Agent initialized with expert behavior.")
        if checkpoint_manager is not None:
            checkpoint_manager.save_pretrained(self.agent)
        return last_metrics

