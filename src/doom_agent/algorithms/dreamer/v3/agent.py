"""
Dreamer V3 Agent Adapter for NM512 implementation.

Wraps the NM512/dreamerv3-torch implementation to fit our interface, enforcing
discrete-action defaults, isolated train/eval recurrent states, and supervised
Behavior Cloning support.
"""

import pathlib
import sys
from typing import Optional

import numpy as np
import ruamel.yaml as yaml
import torch

# Add NM512 repo directory to path so we can import its modules directly
nm512_path = pathlib.Path(__file__).parent.resolve() / "nm512_dreamer"

if str(nm512_path) not in sys.path:
    sys.path.insert(0, str(nm512_path))

try:
    import dreamer
    import exploration as expl  # noqa: F401
    import tools
except ImportError:
    print("Error: Could not import NM512 Dreamer implementation.")
    print(f"Make sure {nm512_path} exists and contains tools.py, dreamer.py, etc.")
    raise


class DoomObsSpace:
    def __init__(self, shape):
        self.shape = shape

    def __repr__(self):
        return f"Box({self.shape}, uint8)"


class DoomActSpace:
    def __init__(self, n):
        self.n = n
        self.shape = (n,)
        self.discrete = True

    def __repr__(self):
        return f"Discrete({self.n})"


class AttributeDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class DoomDictObsSpace:
    def __init__(self, spaces):
        self.spaces = spaces

    def __repr__(self):
        return f"Dict({self.spaces})"


def _normalize_legacy_actor_keys(config: dict) -> dict:
    """Translate legacy flat keys (`actor_dist`, `actor_entropy`) into NM512's nested `actor` dict."""
    normalized = dict(config)
    actor_overrides = dict(normalized.get("actor", {})) if isinstance(normalized.get("actor"), dict) else {}

    if "actor_dist" in normalized:
        actor_overrides.setdefault("dist", normalized.pop("actor_dist"))
    if "actor_entropy" in normalized:
        actor_overrides.setdefault("entropy", normalized.pop("actor_entropy"))

    if actor_overrides:
        normalized["actor"] = actor_overrides
    return normalized


class DreamerV3Agent:
    """Adapter for NM512 Dreamer V3 agent."""

    def __init__(self, config, run_dir):
        """
        Args:
            config: Dictionary with configuration parameters (merged with defaults).
            run_dir: Path to run directory for logging.
        """
        self.run_dir = pathlib.Path(run_dir)
        self.device = torch.device(config['device'])

        # Load default config from NM512 repo
        default_config_path = nm512_path / "configs.yaml"
        yaml_parser = yaml.YAML(typ='safe', pure=True)
        defaults = yaml_parser.load(default_config_path.read_text())['defaults']

        # NM512 defaults target continuous control (DMC). Override to discrete
        # ViZDoom defaults first so caller configs can still explicitly customize them.
        defaults['actor']['dist'] = 'onehot'
        defaults['actor']['std'] = 'none'
        defaults['imag_gradient'] = 'reinforce'

        normalized_config = _normalize_legacy_actor_keys(config)

        # Merge caller config into defaults recursively
        self.config = AttributeDict(defaults)
        self._recursive_update(self.config, normalized_config)
        self._ensure_attribute_dict(self.config)

        # Map action_dim to num_actions for NM512 compatibility
        if 'action_dim' in normalized_config:
            self.config.num_actions = normalized_config['action_dim']

        # Ensure critical configs match Doom
        self.config.logdir = str(self.run_dir)
        self.config.traindir = str(self.run_dir / "train_eps")
        self.config.evaldir = str(self.run_dir / "eval_eps")

        # Start logger at step=action_repeat to prevent immediate step-0 triggers
        self.logger = tools.Logger(self.run_dir, self.config.action_repeat)

        self.vector_dim = int(self.config.get('vector_dim', 0)) if self.config.get('use_vector_obs', False) else 0
        obs_spaces = {'image': DoomObsSpace(self.config.obs_shape)}
        if self.vector_dim > 0:
            obs_spaces['vector'] = DoomObsSpace((self.vector_dim,))
            self.config.encoder['mlp_keys'] = 'vector'
            self.config.decoder['mlp_keys'] = 'vector'

        self.obs_space = DoomDictObsSpace(obs_spaces)
        self.act_space = DoomActSpace(self.config.action_dim)
        self.dataset = iter([])

        # Disable NM512's internal dataset training/logging loops; we drive training explicitly
        self.config.train_every = 10**9
        self.config.pretrain = 0
        self.config.train_ratio = 1e-10
        self.config.log_every = 10**9
        self.config.video_pred_log = False

        self.agent = dreamer.Dreamer(
            self.obs_space,
            self.act_space,
            self.config,
            self.logger,
            self.dataset,
        ).to(self.device)

        self.agent._should_train = lambda step: False
        self.agent._should_pretrain = lambda: False

        if self.config.get('compile', False) and hasattr(torch, "compile"):
            print("Warning: torch.compile enabled. Unwrapping _orig_mod for internal training methods.")
            self.agent = torch.compile(self.agent)

        # Separate recurrent states so mid-training evaluation/video callbacks never
        # clobber the parallel training environments' latent state.
        self.train_state = None
        self.eval_state = None

    @property
    def _raw_agent(self):
        """Return underlying Dreamer module even if wrapped with torch.compile."""
        return getattr(self.agent, "_orig_mod", self.agent)

    @property
    def state(self):
        """Backwards-compatible alias for the training recurrent state."""
        return self.train_state

    @state.setter
    def state(self, value):
        self.train_state = value

    def _get_state(self, eval_mode: bool):
        return self.eval_state if eval_mode else self.train_state

    def _set_state(self, eval_mode: bool, value):
        if eval_mode:
            self.eval_state = value
        else:
            self.train_state = value

    def _state_batch_size(self, state) -> Optional[int]:
        if state is None:
            return None
        latent_state = state[0]
        if isinstance(latent_state, dict):
            return list(latent_state.values())[0].shape[0]
        return latent_state.shape[0]

    def select_action(self, obs, eval_mode=False, deterministic=None, is_first=None, vector=None):
        """
        Select action for environment interaction.

        Args:
            obs: Observation (H, W, C) or (N, H, W, C) numpy array, uint8.
            eval_mode: True for deterministic evaluation using isolated eval_state.
            deterministic: Alias for eval_mode (used by some callbacks).
            is_first: Boolean or sequence of booleans indicating episode start.
            vector: Optional (D,) or (N, D) float32 internal telemetry vector.
        """
        if deterministic is not None:
            eval_mode = deterministic

        training = not eval_mode
        was_training = self.agent.training
        if training and not was_training:
            self.agent.train()
        elif not training and was_training:
            self.agent.eval()

        try:
            with torch.no_grad():
                if obs.ndim == 3:
                    obs = obs[None, ...]
                    n_envs = 1
                else:
                    n_envs = obs.shape[0]

                current_state = self._get_state(eval_mode)
                expected_batch = self._state_batch_size(current_state)
                if expected_batch is not None and expected_batch != n_envs:
                    current_state = None

                if is_first is None:
                    is_first = [current_state is None] * n_envs
                elif isinstance(is_first, bool):
                    is_first = [is_first] * n_envs

                data = {
                    'image': torch.as_tensor(obs, device=self.device),
                    'is_first': torch.as_tensor(is_first, device=self.device),
                    'is_terminal': torch.zeros(n_envs, dtype=torch.bool, device=self.device),
                }
                if self.vector_dim > 0:
                    if vector is None:
                        vec_tensor = torch.zeros((n_envs, self.vector_dim), dtype=torch.float32, device=self.device)
                    else:
                        vec_arr = np.asarray(vector, dtype=np.float32)
                        if vec_arr.ndim == 1:
                            vec_arr = vec_arr[None, ...]
                        vec_tensor = torch.as_tensor(vec_arr, dtype=torch.float32, device=self.device)
                    data['vector'] = vec_tensor

                policy_output, next_state = self.agent(
                    data,
                    reset=data['is_first'],
                    state=current_state,
                    training=training,
                )
                self._set_state(eval_mode, next_state)

                action = policy_output['action'].cpu().numpy()
                if n_envs > 1:
                    return np.argmax(action, axis=-1)
                return np.argmax(action[0])
        finally:
            # Restore training mode after evaluation inference
            if eval_mode and was_training:
                self.agent.train()

    def _prepare_batch(self, batch) -> dict:
        """Convert ReplayBuffer / OfflineDoomDataset batch to NM512 Dreamer format."""
        data = {
            'image': batch['obs'].to(dtype=torch.uint8, device=self.device),
            'action': torch.nn.functional.one_hot(
                batch['action'].long(), self.config.action_dim
            ).to(self.device),
            'reward': batch['reward'].to(self.device),
            'is_first': batch['is_first'].to(self.device),
            'is_terminal': batch['done'].to(self.device),
            'is_last': batch['done'].to(self.device),
        }
        if self.vector_dim > 0:
            if 'vector' in batch:
                data['vector'] = batch['vector'].to(dtype=torch.float32, device=self.device)
            else:
                b, t = batch['reward'].shape
                data['vector'] = torch.zeros((b, t, self.vector_dim), dtype=torch.float32, device=self.device)
        return data

    def train_step(self, batch, freeze_actor: bool = False):
        """
        Train World Model and Actor-Critic (imagination) on a sequence batch.
        When `freeze_actor=True` (soft BC->RL critic warmup), the actor parameters
        are kept intact while calibrating the world model and critic.
        """
        if freeze_actor:
            return self.train_critic_warmup_step(batch)
        data = self._prepare_batch(batch)
        raw_agent = self._raw_agent
        raw_agent.train()
        raw_agent._train(data)
        return {k: v[-1] for k, v in raw_agent._metrics.items()}

    def train_critic_warmup_step(self, batch):
        """
        Soft BC->RL transition step: updates World Model and Value Critic in
        imagination while keeping the BC-pretrained Actor frozen.
        """
        data = self._prepare_batch(batch)
        raw_agent = self._raw_agent
        raw_agent.train()

        post, _, wm_metrics = raw_agent._wm._train(data)
        behavior = raw_agent._task_behavior
        behavior._update_slow_target()

        reward_fn = lambda f, s, a: raw_agent._wm.heads["reward"](
            raw_agent._wm.dynamics.get_feat(s)
        ).mode()

        use_amp = bool(behavior._use_amp and self.device.type == 'cuda')
        with torch.no_grad():
            with torch.amp.autocast(self.device.type, enabled=use_amp):
                imag_feat, imag_state, imag_action = behavior._imagine(
                    post, behavior.actor, behavior._config.imag_horizon
                )
                reward = reward_fn(imag_feat, imag_state, imag_action)
                target, weights, _ = behavior._compute_target(imag_feat, imag_state, reward)

        with tools.RequiresGrad(behavior.value):
            with torch.amp.autocast(self.device.type, enabled=use_amp):
                value = behavior.value(imag_feat[:-1].detach())
                target_t = torch.stack(target, dim=1)
                value_loss = -value.log_prob(target_t.detach())
                slow_target = behavior._slow_value(imag_feat[:-1].detach())
                if behavior._config.critic["slow_target"]:
                    value_loss -= value.log_prob(slow_target.mode().detach())
                value_loss = torch.mean(weights[:-1] * value_loss[:, :, None])

        value_metrics = behavior._value_opt(
            value_loss, behavior.value.parameters(), retain_graph=False
        )
        metrics = dict(wm_metrics)
        metrics.update(value_metrics)
        metrics['critic_warmup'] = 1.0
        return metrics

    def train_bc_step(self, batch):
        """
        Supervised Behavior Cloning pre-training step:
        1. Trains the World Model on expert trajectories to learn Doom representations.
        2. Trains the Actor via maximum likelihood (negative log-prob) on expert actions.
        """
        data = self._prepare_batch(batch)
        raw_agent = self._raw_agent
        raw_agent.train()

        # 1. World model representation & dynamics update on expert sequences
        post, _, wm_metrics = raw_agent._wm._train(data)

        # 2. Supervised actor update on detached latent features
        behavior = raw_agent._task_behavior
        feat = raw_agent._wm.dynamics.get_feat(post).detach()
        target_actions = data['action'].to(dtype=feat.dtype)

        use_amp = bool(behavior._use_amp and self.device.type == 'cuda')
        with tools.RequiresGrad(behavior.actor):
            with torch.amp.autocast(self.device.type, enabled=use_amp):
                actor_dist = behavior.actor(feat)
                bc_loss = -actor_dist.log_prob(target_actions).mean()

        actor_metrics = behavior._actor_opt(
            bc_loss, behavior.actor.parameters(), retain_graph=False
        )

        with torch.no_grad():
            pred_indices = actor_dist.mode().argmax(dim=-1)
            target_indices = target_actions.argmax(dim=-1)
            bc_accuracy = (pred_indices == target_indices).float().mean().item()

        metrics = dict(wm_metrics)
        metrics.update(actor_metrics)
        metrics['bc_loss'] = float(bc_loss.detach().cpu().item())
        metrics['bc_accuracy'] = bc_accuracy
        metrics['total_loss'] = float(wm_metrics.get('model_loss', 0.0)) + metrics['bc_loss']
        return metrics

    def predict_imagination_video(self, batch) -> torch.Tensor:
        """
        Generate a World Model open-loop rollout comparison video (Truth | Pred | Error)
        with shape (B, T, H*3, W, C) in [0, 1].
        """
        data = self._prepare_batch(batch)
        if data['image'].shape[1] <= 5:
            raise ValueError(
                f"video_pred requires sequence length > 5, got {data['image'].shape[1]}"
            )

        wm = self._raw_agent._wm
        was_training = wm.training
        wm.eval()
        try:
            with torch.no_grad():
                video = wm.video_pred(data)
            return torch.clamp(video, 0.0, 1.0)
        finally:
            if was_training:
                wm.train()

    def reset_state(self, eval_mode: Optional[bool] = None):
        """
        Reset recurrent latent state.
        If `eval_mode` is True/False, only that slot is reset; if None, both are reset.
        """
        if eval_mode is None:
            self.train_state = None
            self.eval_state = None
        elif eval_mode:
            self.eval_state = None
        else:
            self.train_state = None

    def save(self, path):
        torch.save(self.agent.state_dict(), path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and 'agent_state_dict' in checkpoint:
            state_dict = checkpoint['agent_state_dict']
        else:
            state_dict = checkpoint

        checkpoint_clean = {
            k.replace("_orig_mod.", ""): v for k, v in state_dict.items()
        }
        model_keys = self.agent.state_dict().keys()
        clean_to_model = {k.replace("_orig_mod.", ""): k for k in model_keys}

        final_state_dict = {
            clean_to_model[clean_name]: value
            for clean_name, value in checkpoint_clean.items()
            if clean_name in clean_to_model
        }
        self.agent.load_state_dict(final_state_dict, strict=False)

    def _recursive_update(self, d, u):
        for k, v in u.items():
            if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                self._recursive_update(d[k], v)
            else:
                d[k] = v

    def _ensure_attribute_dict(self, d):
        for k, v in d.items():
            if isinstance(v, dict):
                d[k] = AttributeDict(v)
                self._ensure_attribute_dict(d[k])
