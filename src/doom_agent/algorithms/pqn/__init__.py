"""PQN (Parallelized Q-Network) + V-SimBa: buffer-free, target-free Q-learning."""

from doom_agent.algorithms.pqn.agent import PQNAgent
from doom_agent.algorithms.pqn.network import PQNNetwork

__all__ = ["PQNNetwork", "PQNAgent"]
