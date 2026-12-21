from pathlib import Path
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

try:
    import wandb
except ImportError:
    wandb = None


class ImaginationVideoCallback:
    """Callback to record World Model open-loop imagination videos to TensorBoard and W&B."""

    def __init__(self, agent, log_dir, render_freq=1000):
        self.agent = agent  # DreamerV3Agent adapter
        self.log_dir = Path(log_dir)
        self.render_freq = render_freq
        self.writer = SummaryWriter(log_dir=log_dir)

    def should_render(self, global_step):
        # Caller manages frequency via last_imag_log_step to handle n_envs > 1 increments
        return bool(self.render_freq and self.render_freq > 0)

    def record_imagination(self, global_step, batch):
        """Record Truth | Prediction | Error rollout video for a replay batch."""
        if not self.should_render(global_step) or not hasattr(self.agent, "predict_imagination_video"):
            return

        try:
            # video shape: (B, T, H*3, W, C) in [0, 1]
            video = self.agent.predict_imagination_video(batch)

            # Take first sequence -> (T, C, H*3, W)
            first_seq_tchw = video[0].permute(0, 3, 1, 2).detach().cpu()

            # TensorBoard expects (N, T, C, H, W)
            self.writer.add_video(
                "imagination/truth_pred_error",
                first_seq_tchw.unsqueeze(0),
                global_step,
                fps=15,
            )

            if wandb and wandb.run:
                # wandb.Video expects (T, C, H, W) uint8 in [0, 255]
                video_wb = (first_seq_tchw.numpy() * 255.0).clip(0, 255).astype(np.uint8)
                wandb.log(
                    {
                        "imagination/truth_pred_error": wandb.Video(
                            video_wb, fps=15, format="gif"
                        )
                    },
                    step=global_step,
                )
        except Exception as e:
            print(f"Warning: Failed to log imagination video: {e}")

    def close(self):
        """Close the TensorBoard SummaryWriter."""
        self.writer.close()
