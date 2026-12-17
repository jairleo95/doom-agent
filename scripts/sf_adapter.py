import json
import sys
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import torch
from sample_factory.model.actor_critic import create_actor_critic
from sample_factory.utils.attr_dict import AttrDict

# Add project root to path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

# Exact branch sizes of Sample Factory's `doom_action_space_full_discretized(with_use=False)`:
# [move_fb (3), move_rl (3), select_weapon (8), attack (2), sprint (2), turn_delta (21)] -> 39 logits
SF_DOOM_BRANCH_SIZES = (3, 3, 8, 2, 2, 21)
SF_TURN_CENTER_BIN = 10  # Center of 21-bin [-12.5, +12.5] turn delta (0 deg/tick)


def decode_sf_doom_actions_to_universal(branch_actions: np.ndarray) -> list:
    """
    Translate Sample Factory's 6-branch `doom_action_space_full_discretized`
    action tuple into the 7-button universal vector:
    [FWD, BWD, MOVE_LEFT, MOVE_RIGHT, TURN_LEFT, TURN_RIGHT, ATTACK].
    """
    move_fb, move_rl, _weapon, attack, _sprint, turn_bin = [int(x) for x in branch_actions]
    universal = [0] * 7

    if move_fb == 1:
        universal[0] = 1  # MOVE_FORWARD
    elif move_fb == 2:
        universal[1] = 1  # MOVE_BACKWARD

    if move_rl == 1:
        universal[3] = 1  # MOVE_RIGHT
    elif move_rl == 2:
        universal[2] = 1  # MOVE_LEFT

    if turn_bin < SF_TURN_CENTER_BIN:
        universal[4] = 1  # TURN_LEFT
    elif turn_bin > SF_TURN_CENTER_BIN:
        universal[5] = 1  # TURN_RIGHT

    if attack == 1:
        universal[6] = 1  # ATTACK

    return universal


class SampleFactoryAdapter:
    def __init__(self, model_dir):
        self.device = torch.device("cpu")

        config_path = Path(model_dir) / "config.json"
        with open(config_path, "r") as f:
            json_params = json.load(f)

        self.cfg = AttrDict(json_params)
        self.cfg.env_frameskip = getattr(self.cfg, "env_frameskip", 4)
        if not hasattr(self.cfg, "hidden_size"):
            self.cfg.hidden_size = getattr(self.cfg, "rnn_size", 512)
        if not hasattr(self.cfg, "rnn_size"):
            self.cfg.rnn_size = self.cfg.hidden_size

        self._rnn_multiplier = 2 if getattr(self.cfg, "rnn_type", "lstm") == "lstm" else 1

        checkpoint_path = Path(model_dir) / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        res_h = int(getattr(self.cfg, "res_h", 72))
        res_w = int(getattr(self.cfg, "res_w", 128))
        self.obs_size_wh = (res_w, res_h)

        obs_box = gym.spaces.Box(low=0, high=255, shape=(3, res_h, res_w), dtype=np.uint8)
        obs_space = gym.spaces.Dict({"obs": obs_box})
        action_space = gym.spaces.Tuple([gym.spaces.Discrete(n) for n in SF_DOOM_BRANCH_SIZES])

        self.actor_critic = create_actor_critic(self.cfg, obs_space, action_space)

        # Remap legacy Sample Factory encoder keys
        sd = checkpoint["model"]
        remapped_sd = {}
        for k, v in sd.items():
            if "measurements" in k:
                continue
            new_k = k.replace("encoder.basic_encoder", "encoder.encoders.obs")
            remapped_sd[new_k] = v

        self.actor_critic.load_state_dict(remapped_sd, strict=False)
        self.actor_critic.to(self.device)
        self.actor_critic.eval()

        self.rnn_states = self._initial_rnn_states()
        print(f"Sample Factory model loaded from {model_dir}")

    def _initial_rnn_states(self) -> torch.Tensor:
        """Create zeroed RNN state tensor with exact LSTM/GRU hidden dimensions."""
        state_dim = self._rnn_multiplier * int(self.cfg.rnn_size)
        return torch.zeros([1, state_dim], dtype=torch.float32, device=self.device)

    def select_action(self, obs, health=100, ammo=50, frags=0):
        if self.actor_critic is None:
            return [0] * 7

        with torch.no_grad():
            obs_resized = cv2.resize(obs, self.obs_size_wh, interpolation=cv2.INTER_AREA)
            obs_torch = (
                torch.from_numpy(obs_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            )
            obs_dict = {"obs": obs_torch.to(self.device)}

            res = self.actor_critic(obs_dict, self.rnn_states)
            self.rnn_states = res["new_rnn_states"]

            branch_actions = res["actions"].squeeze(0).cpu().numpy()
            return decode_sf_doom_actions_to_universal(branch_actions)

    def reset(self):
        if self.actor_critic is not None:
            self.rnn_states = self._initial_rnn_states()
