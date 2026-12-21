"""
VizDoom environment wrappers for Dreamer V3.

Similar to PPO v5 envs.py but adapted for Dreamer V3's requirements.
"""

import cv2
import numpy as np
from vizdoom import DoomGame, Mode, ScreenFormat, ScreenResolution, Button, GameVariable
from collections import deque

from doom_agent.paths import scenario_path
from doom_agent.common.actions import COMBAT_ACTION_VECTORS, UNIVERSAL_ACTION_VECTORS

GAME_STATE_VECTOR_DIM = 5  # [health/100, ammo/100, armor/100, selected_weapon/7, frag_delta]


def robust_transpose(frame):
    """Ensure frame is in (H, W, C) format."""
    if frame is None or frame.ndim < 2:
        return frame
    
    # If it's (C, H, W) - VizDoom default
    if frame.ndim == 3 and frame.shape[0] <= 4:
        return np.transpose(frame, (1, 2, 0))
    
    # Already (H, W, C) or (H, W)
    return frame


def preprocess_frame(frame, out_size=(64, 64), color=False):
    """Preprocess VizDoom frame to normalized image."""
    frame = robust_transpose(frame)
    if frame is None or frame.size == 0:
        channels = 3 if color else 1
        return np.zeros((out_size[1], out_size[0], channels), dtype=np.uint8)
    
    if not color:
        if frame.ndim == 3 and frame.shape[-1] > 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        if frame.ndim == 2:
            frame = frame[..., None]
    
    resized = cv2.resize(frame, out_size, interpolation=cv2.INTER_AREA)
    
    if resized.ndim == 2:
        resized = resized[..., None]
        
    return resized.astype(np.uint8)


def deathmatch_actions():
    """Action list for deathmatch scenario."""
    # Standard: [FWD, BWD, L, R, TL, TR, ATK]
    return [
        [1, 0, 0, 0, 0, 0, 0],  # 0: forward
        [0, 1, 0, 0, 0, 0, 0],  # 1: backward
        [0, 0, 1, 0, 0, 0, 0],  # 2: move left
        [0, 0, 0, 1, 0, 0, 0],  # 3: move right
        [0, 0, 0, 0, 1, 0, 0],  # 4: turn left
        [0, 0, 0, 0, 0, 1, 0],  # 5: turn right
        [0, 0, 0, 0, 0, 0, 1],  # 6: attack
    ]


def deadly_corridor_actions():
    """Action list for deadly_corridor scenario."""
    # Standard: [FWD, BWD, L, R, TL, TR, ATK]
    return [
        [1, 0, 0, 0, 0, 0, 0],  # forward
        [0, 0, 0, 0, 0, 0, 1],  # attack
        [1, 0, 0, 0, 0, 0, 1],  # forward + attack
        [0, 0, 0, 0, 1, 0, 0],  # turn left
        [0, 0, 0, 0, 0, 1, 0],  # turn right
        [0, 0, 0, 0, 1, 0, 1],  # turn left + attack
        [0, 0, 0, 0, 0, 1, 1],  # turn right + attack
        [0, 0, 1, 0, 0, 0, 0],  # strafe left
        [0, 0, 0, 1, 0, 0, 0],  # strafe right
        [0, 1, 0, 0, 0, 0, 0],  # backward
        [1, 0, 0, 0, 1, 0, 0],  # forward + turn left
        [1, 0, 0, 0, 0, 1, 0],  # forward + turn right
    ]


def defend_actions():
    """Action list for defend_the_center (TURN_LEFT, TURN_RIGHT, ATTACK)."""
    return [
        [1, 0, 0],  # turn left
        [0, 1, 0],  # turn right
        [0, 0, 1],  # attack
        [0, 0, 0],  # no-op (helps steady aim)
    ]


# Universal Buttons (Superset)
UNIVERSAL_BUTTONS = [
    Button.MOVE_FORWARD,
    Button.MOVE_BACKWARD,
    Button.MOVE_LEFT,
    Button.MOVE_RIGHT,
    Button.TURN_LEFT,
    Button.TURN_RIGHT,
    Button.ATTACK
]

def universal_actions():
    """
    Universal 12-action set based on UNIVERSAL_BUTTONS.
    Indices: FWD(0), BWD(1), L(2), R(3), TL(4), TR(5), ATK(6)
    """
    return [list(action) for action in UNIVERSAL_ACTION_VECTORS]


def combat_actions():
    """Extended 14-action FPS combat set adding strafe-left/right + attack."""
    return [list(action) for action in COMBAT_ACTION_VECTORS]


class DoomDreamerEnv:
    """VizDoom environment wrapper for Dreamer V3."""
    
    def __init__(
        self, 
        scenario='deathmatch.cfg', 
        actions=None,
        frame_skip=4,
        window_visible=False,
        doom_skill=None,
        living_reward=None,
        health_penalty=0.0,
        ammo_penalty=0.0,
        frag_bonus=10.0,
        movement_reward=0.0,
        obs_shape=(64, 64, 1)
    ):
        """
        Args:
            scenario: Path to scenario config file
            actions: List of action vectors
            frame_skip: Number of frames to skip per action
            window_visible: Whether to show game window
            doom_skill: Difficulty level (1-5)
            living_reward: Reward per step (can be negative)
            health_penalty: Penalty per health point lost
            ammo_penalty: Penalty per ammo point used
            frag_bonus: Bonus reward per frag/kill
        """
        self.frame_skip = frame_skip
        self.actions = actions or deathmatch_actions()
        self.health_penalty = health_penalty
        self.ammo_penalty = ammo_penalty
        self.frag_bonus = frag_bonus
        self.movement_reward = movement_reward
        self.obs_shape = obs_shape
        self.color = (obs_shape[-1] == 3)
        self.out_size = (obs_shape[1], obs_shape[0]) # (W, H) for cv2.resize
        
        # Cache for high-resolution video recording
        self.last_high_res_render = None
        
        self.game = DoomGame()
        self.game.load_config(scenario_path(scenario))
        self.game.set_mode(Mode.PLAYER)
        self.game.set_sound_enabled(False)
        
        if doom_skill is not None:
            self.game.set_doom_skill(int(doom_skill))
        if living_reward is not None:
            self.game.set_living_reward(float(living_reward))
            
        # Add position and multimodal telemetry variables for reward shaping & MLP encoder
        self.game.add_available_game_variable(GameVariable.POSITION_X)
        self.game.add_available_game_variable(GameVariable.POSITION_Y)
        self.game.add_available_game_variable(GameVariable.ARMOR)
        self.game.add_available_game_variable(GameVariable.SELECTED_WEAPON)
        
        self.game.set_screen_format(ScreenFormat.RGB24)
        self.game.set_screen_resolution(ScreenResolution.RES_320X240)
        self.game.set_window_visible(window_visible)
        self.game.init()
        
        # Universal Action Mapping Logic
        game_buttons = self.game.get_available_buttons()
        self.button_map = []
        is_universal = self.actions and len(self.actions[0]) == len(UNIVERSAL_BUTTONS)
        
        if is_universal:
            # Create a map from UNIVERSAL_BUTTONS to current scenario buttons
            for b in UNIVERSAL_BUTTONS:
                if b in game_buttons:
                    self.button_map.append(game_buttons.index(b))
                else:
                    self.button_map.append(None)
        
        # Map game variable names to their indices in state.game_variables
        avail_vars = list(self.game.get_available_game_variables())
        self._var_index = {var: idx for idx, var in enumerate(avail_vars)}
        self._frag_idx = self._first_var_index(GameVariable.KILLCOUNT, GameVariable.FRAGCOUNT)
        self._ammo_idx = self._first_var_index(GameVariable.AMMO2, GameVariable.SELECTED_WEAPON_AMMO)
        self._health_idx = self._first_var_index(GameVariable.HEALTH)
        self._pos_x_idx = self._first_var_index(GameVariable.POSITION_X)
        self._pos_y_idx = self._first_var_index(GameVariable.POSITION_Y)
        self._armor_idx = self._first_var_index(GameVariable.ARMOR)
        self._weapon_idx = self._first_var_index(GameVariable.SELECTED_WEAPON)

        # Track game variables for reward shaping & multimodal vector state
        self.last_frag_count = 0.0
        self.last_health = 100.0
        self.last_ammo = 0.0
        self.last_armor = 0.0
        self.last_weapon = 0.0
        self.last_frag_delta = 0.0
        self.episode_ammo_consumed = 0.0
        self.last_x = 0.0
        self.last_y = 0.0
        
        # History for stagnation detection and net displacement
        self.pos_history = deque(maxlen=20)
        self.stagnation_penalty = 0.1

    def _first_var_index(self, *candidates):
        for var in candidates:
            if var in self._var_index:
                return self._var_index[var]
        return None

    @staticmethod
    def _read_var(game_variables, idx, default):
        if idx is not None and idx < len(game_variables):
            return float(game_variables[idx])
        return default

    def get_state_vector(self) -> np.ndarray:
        """Return normalized 5D internal telemetry vector for multimodal encoders."""
        return np.array(
            [
                np.clip(self.last_health / 100.0, 0.0, 2.0),
                np.clip(self.last_ammo / 100.0, 0.0, 3.0),
                np.clip(self.last_armor / 100.0, 0.0, 2.0),
                np.clip(self.last_weapon / 7.0, 0.0, 1.5),
                np.clip(self.last_frag_delta, -1.0, 5.0),
            ],
            dtype=np.float32,
        )
        
    def reset(self):
        """Reset environment and return initial observation."""
        self.game.new_episode()
        self.last_frag_count = 0.0
        self.last_health = 100.0
        self.last_ammo = 0.0
        self.last_armor = 0.0
        self.last_weapon = 0.0
        self.last_frag_delta = 0.0
        self.episode_ammo_consumed = 0.0
        self.pos_history.clear()
        
        state = self.game.get_state()
        if state and state.game_variables is not None:
            gv = state.game_variables
            self.last_frag_count = self._read_var(gv, self._frag_idx, 0.0)
            self.last_ammo = self._read_var(gv, self._ammo_idx, 0.0)
            self.last_health = self._read_var(gv, self._health_idx, 100.0)
            self.last_armor = self._read_var(gv, self._armor_idx, 0.0)
            self.last_weapon = self._read_var(gv, self._weapon_idx, 0.0)
            if self._pos_x_idx is not None and self._pos_y_idx is not None:
                self.last_x = self._read_var(gv, self._pos_x_idx, 0.0)
                self.last_y = self._read_var(gv, self._pos_y_idx, 0.0)
                self.pos_history.append((self.last_x, self.last_y))
            
        # Cache color high-res version for video recorder
        if state and state.screen_buffer is not None:
            self.last_high_res_render = robust_transpose(state.screen_buffer)
        
        return preprocess_frame(state.screen_buffer if state else None, self.out_size, color=self.color)
    
    def step(self, action_idx):
        """Take a step using an action index."""
        action_vec = self.actions[action_idx]
        return self.step_manual(action_vec)
    
    def step_manual(self, action_vec):
        """
        Take a step using a manual action vector.
        Handles translation, VizDoom execution, and reward shaping.
        """
        # (Implicitly uses the logic below, I'll update the return statement)
        # 1. Translation (Universal Mapping)
        if self.button_map:
            actual_action = [0] * len(self.game.get_available_buttons())
            for i, mapped_idx in enumerate(self.button_map):
                if mapped_idx is not None and i < len(action_vec) and action_vec[i] == 1:
                    actual_action[mapped_idx] = 1
            action_vec = actual_action
            
        # 2. Execution
        reward = self.game.make_action(action_vec, self.frame_skip)
        done = self.game.is_episode_finished()
        
        if not done:
            state = self.game.get_state()
            
            # Cache color high-res version for video recorder
            if state and state.screen_buffer is not None:
                self.last_high_res_render = robust_transpose(state.screen_buffer)
            
            # 3. State update & Reward shaping
            self.last_frag_delta = 0.0
            if state and state.game_variables is not None:
                gv = state.game_variables
                frag_count = self._read_var(gv, self._frag_idx, self.last_frag_count)
                ammo = self._read_var(gv, self._ammo_idx, self.last_ammo)
                health = self._read_var(gv, self._health_idx, self.last_health)
                self.last_armor = self._read_var(gv, self._armor_idx, self.last_armor)
                self.last_weapon = self._read_var(gv, self._weapon_idx, self.last_weapon)
                
                # Frag bonus
                if frag_count > self.last_frag_count:
                    self.last_frag_delta = frag_count - self.last_frag_count
                    reward += self.last_frag_delta * self.frag_bonus
                
                # Ammo consumption & penalty
                if ammo < self.last_ammo:
                    used = self.last_ammo - ammo
                    self.episode_ammo_consumed += used
                    reward -= used * self.ammo_penalty
                
                # Health penalty
                if health < self.last_health:
                    reward -= (self.last_health - health) * self.health_penalty
                
                self.last_frag_count = frag_count
                self.last_ammo = ammo
                self.last_health = health

                # Movement reward (Anti-camping & Anti-stuck)
                if self._pos_x_idx is not None and self._pos_y_idx is not None:
                    x = self._read_var(gv, self._pos_x_idx, self.last_x)
                    y = self._read_var(gv, self._pos_y_idx, self.last_y)
                    
                    if len(self.pos_history) == self.pos_history.maxlen:
                        old_x, old_y = self.pos_history[0]
                        net_dist = np.sqrt((x - old_x)**2 + (y - old_y)**2)
                        
                        if net_dist > 5.0: 
                            reward += net_dist * self.movement_reward
                        elif self.movement_reward > 0:
                            reward -= self.stagnation_penalty
                            
                    self.pos_history.append((x, y))
                    self.last_x = x
                    self.last_y = y
            
            obs = preprocess_frame(state.screen_buffer if state else None, self.out_size, color=self.color)
        else:
            obs = np.zeros(self.obs_shape, dtype=np.uint8)
        
        info = {
            'health': self.last_health,
            'ammo': self.last_ammo,
            'armor': self.last_armor,
            'weapon': self.last_weapon,
            'ammo_consumed': self.episode_ammo_consumed,
            'frags': self.last_frag_count,
            'pos_x': self.last_x,
            'pos_y': self.last_y,
            'vector': self.get_state_vector(),
        }
        
        return obs, reward, done, info

    def close(self):
        """Close the environment."""
        self.game.close()
