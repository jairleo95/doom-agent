"""Shared agent protocol enforcing a unified evaluation interface (ISP / DIP)."""

from typing import List, Protocol, runtime_checkable
import numpy as np


@runtime_checkable
class BaseAgent(Protocol):
    """Common interface implemented by DreamerV3 and all SOTA benchmark adapters."""

    def select_action(
        self,
        obs: np.ndarray,
        health: float = 100.0,
        ammo: float = 50.0,
        frags: float = 0.0,
    ) -> List[int]:
        """Return a 7-button universal action vector [FWD, BWD, L, R, TL, TR, ATK]."""
        ...

    def reset(self) -> None:
        """Reset episode-level recurrent state or frame history."""
        ...

