"""BaseAgent adapters for Top 4 native algorithms (Mamba-PPO, PQN, R2I, TWISTER, EfficientZero V2)."""

from typing import Optional

from doom_agent.algorithms.efficientzero_v2.agent import EfficientZeroV2Agent
from doom_agent.algorithms.mamba_ppo.agent import MambaPPOAgent
from doom_agent.algorithms.pqn.agent import PQNAgent
from doom_agent.algorithms.r2i.agent import R2IAgent
from doom_agent.algorithms.twister.agent import TWISTERAgent
from doom_agent.baselines.common import NativePolicyAdapter


class MambaPPOAdapter(NativePolicyAdapter):
    def __init__(self, checkpoint_path: str, device: Optional[str] = None):
        super().__init__(MambaPPOAgent, checkpoint_path, device=device)


class PQNAdapter(NativePolicyAdapter):
    def __init__(self, checkpoint_path: str, device: Optional[str] = None):
        super().__init__(PQNAgent, checkpoint_path, device=device)


class R2IAdapter(NativePolicyAdapter):
    def __init__(self, checkpoint_path: str, device: Optional[str] = None):
        super().__init__(R2IAgent, checkpoint_path, device=device)


class TWISTERAdapter(NativePolicyAdapter):
    def __init__(self, checkpoint_path: str, device: Optional[str] = None):
        super().__init__(TWISTERAgent, checkpoint_path, device=device)


class EfficientZeroV2Adapter(NativePolicyAdapter):
    def __init__(self, checkpoint_path: str, device: Optional[str] = None):
        super().__init__(EfficientZeroV2Agent, checkpoint_path, device=device)
