import json
import os
import numpy as np
from torch.utils.tensorboard import SummaryWriter

try:
    import wandb
except ImportError:
    wandb = None


class MetricsCallback:
    """Logs training and episode metrics to JSON, TensorBoard, and W&B."""

    def __init__(self, log_path='logs', name='metrics'):
        self.log_path = log_path
        self.metrics_file = os.path.join(log_path, f'{name}.json')
        self.metrics = {
            'episode_rewards': [],
            'episode_lengths': [],
            'episode_times': [],
            'world_model_losses': [],
            'actor_losses': [],
            'critic_losses': [],
            'eval_mean_rewards': [],
            'eval_mean_lengths': [],
            'frags': [],
            'health': [],
            'ammo': [],
            'ammo_consumed': [],
        }

        os.makedirs(log_path, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_path)

    def log_episode(self, episode, reward, length, duration, step=None, info=None):
        """Log episode metrics locally, to TensorBoard, and to W&B."""
        self.metrics['episode_rewards'].append(reward)
        self.metrics['episode_lengths'].append(length)
        self.metrics['episode_times'].append(duration)

        if step is None:
            step = episode

        self.writer.add_scalar('charts/episode_reward', reward, step)
        self.writer.add_scalar('charts/episode_length', length, step)
        self.writer.add_scalar('charts/episode_duration', duration, step)

        wb_data = {
            'charts/episode_reward': reward,
            'charts/episode_length': length,
            'charts/episode_duration': duration,
            'charts/episode': episode,
        }

        if info:
            if 'frags' in info:
                self.metrics['frags'].append(info['frags'])
                self.writer.add_scalar('gameplay/frags', info['frags'], step)
                wb_data['gameplay/frags'] = info['frags']
            if 'health' in info:
                self.metrics['health'].append(info['health'])
                self.writer.add_scalar('gameplay/health_remaining', info['health'], step)
                wb_data['gameplay/health_remaining'] = info['health']
            if 'ammo' in info:
                self.metrics['ammo'].append(info['ammo'])
                self.writer.add_scalar('gameplay/ammo_remaining', info['ammo'], step)
                wb_data['gameplay/ammo_remaining'] = info['ammo']
            if 'ammo_consumed' in info or 'ammo' in info:
                consumed = info.get('ammo_consumed', info['ammo'])
                self.metrics['ammo_consumed'].append(consumed)
                self.writer.add_scalar('gameplay/ammo_consumed', consumed, step)
                wb_data['gameplay/ammo_consumed'] = consumed

        if len(self.metrics['episode_rewards']) >= 100:
            mean_reward = float(np.mean(self.metrics['episode_rewards'][-100:]))
            self.writer.add_scalar('charts/mean_episode_reward_100', mean_reward, step)
            wb_data['charts/mean_episode_reward_100'] = mean_reward

        if wandb and wandb.run:
            wandb.log(wb_data, step=step)

    @staticmethod
    def _tb_key_for(metric_name: str) -> str:
        if 'loss' in metric_name:
            return f"losses/{metric_name}"
        if metric_name == 'fps':
            return f"charts/{metric_name}"
        return f"train/{metric_name}"

    def log_training(self, step, **kwargs):
        """Log training metrics with batched W&B updates and aligned NM512 loss keys."""
        wb_data = {}
        for key, value in kwargs.items():
            if isinstance(value, (int, float, np.number)):
                scalar_val = float(value)
                tb_key = self._tb_key_for(key)
                self.writer.add_scalar(tb_key, scalar_val, step)
                wb_data[tb_key] = scalar_val

        if wb_data and wandb and wandb.run:
            wandb.log(wb_data, step=step)

        wm_loss = kwargs.get('model_loss', kwargs.get('loss'))
        if wm_loss is not None:
            self.metrics['world_model_losses'].append(wm_loss)
        if 'actor_loss' in kwargs:
            self.metrics['actor_losses'].append(kwargs['actor_loss'])
        critic_loss = kwargs.get('value_loss', kwargs.get('critic_loss'))
        if critic_loss is not None:
            self.metrics['critic_losses'].append(critic_loss)
        if 'eval_mean_reward' in kwargs:
            self.metrics['eval_mean_rewards'].append(kwargs['eval_mean_reward'])
        if 'eval_mean_length' in kwargs:
            self.metrics['eval_mean_lengths'].append(kwargs['eval_mean_length'])

    def save(self):
        """Save metrics dictionary to JSON."""
        def convert(o):
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return o

        with open(self.metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2, default=convert)

    def close(self):
        """Close TensorBoard writer."""
        self.writer.close()

    def get_recent_stats(self, n=100):
        """Get summary statistics from the last `n` episodes."""
        if not self.metrics['episode_rewards']:
            return {}

        recent_rewards = self.metrics['episode_rewards'][-n:]
        recent_lengths = self.metrics['episode_lengths'][-n:]

        return {
            'mean_reward': np.mean(recent_rewards),
            'std_reward': np.std(recent_rewards),
            'mean_length': np.mean(recent_lengths),
            'std_length': np.std(recent_lengths),
        }
