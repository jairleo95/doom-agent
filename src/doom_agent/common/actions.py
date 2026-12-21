"""
Shared discrete action definitions, expert button-vector mapping, and
horizontal symmetry permutation helpers.
"""

from typing import Dict, Iterable, List, Optional, Sequence
import numpy as np

# Canonical 7-button order: [FWD, BWD, MOVE_LEFT, MOVE_RIGHT, TURN_LEFT, TURN_RIGHT, ATTACK]
BUTTON_FWD = 0
BUTTON_BWD = 1
BUTTON_MOVE_LEFT = 2
BUTTON_MOVE_RIGHT = 3
BUTTON_TURN_LEFT = 4
BUTTON_TURN_RIGHT = 5
BUTTON_ATTACK = 6

# Button swap pairs for horizontal mirroring
SEVEN_BUTTON_FLIP_PAIRS = (
    (BUTTON_MOVE_LEFT, BUTTON_MOVE_RIGHT),
    (BUTTON_TURN_LEFT, BUTTON_TURN_RIGHT),
)
THREE_BUTTON_DEFEND_FLIP_PAIRS = (
    (0, 1),  # TURN_LEFT <-> TURN_RIGHT in defend_the_center
)

# Priority weights used only when an expert multi-button combo has no exact match
# in the discrete action table (exact matches always have cost 0.0).
DEFAULT_BUTTON_PRIORITY_WEIGHTS = np.array(
    [1.0, 1.0, 1.05, 1.05, 1.2, 1.2, 1.5], dtype=np.float32
)

UNIVERSAL_ACTION_VECTORS: List[List[int]] = [
    [1, 0, 0, 0, 0, 0, 0],  # 0: forward
    [0, 0, 0, 0, 0, 0, 1],  # 1: attack
    [1, 0, 0, 0, 0, 0, 1],  # 2: forward + attack
    [0, 0, 0, 0, 1, 0, 0],  # 3: turn left
    [0, 0, 0, 0, 0, 1, 0],  # 4: turn right
    [0, 0, 0, 0, 1, 0, 1],  # 5: turn left + attack
    [0, 0, 0, 0, 0, 1, 1],  # 6: turn right + attack
    [0, 0, 1, 0, 0, 0, 0],  # 7: strafe left
    [0, 0, 0, 1, 0, 0, 0],  # 8: strafe right
    [0, 1, 0, 0, 0, 0, 0],  # 9: backward
    [1, 0, 0, 0, 1, 0, 0],  # 10: forward + turn left
    [1, 0, 0, 0, 0, 1, 0],  # 11: forward + turn right
]

# Extended 14-action FPS combat set adding strafe+attack for dodging while shooting
COMBAT_ACTION_VECTORS: List[List[int]] = UNIVERSAL_ACTION_VECTORS + [
    [0, 0, 1, 0, 0, 0, 1],  # 12: strafe left + attack
    [0, 0, 0, 1, 0, 0, 1],  # 13: strafe right + attack
]


def map_button_vectors_to_action_indices(
    action_vectors: np.ndarray,
    action_table: Optional[Sequence[Sequence[int]]] = None,
    button_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Map multi-hot button vectors of shape (N, num_buttons) to discrete action
    indices in `action_table`.

    Exact matches always score 0.0 and win uniquely. Unseen compound combinations
    (e.g., from Arnold's multi-button controller) fall back to the closest
    discrete action weighted by combat button priority.
    """
    vecs = np.asarray(action_vectors, dtype=np.float32)
    if vecs.ndim == 1:
        return vecs.astype(np.int64)

    table = np.asarray(
        UNIVERSAL_ACTION_VECTORS if action_table is None else action_table,
        dtype=np.float32,
    )
    if vecs.shape[-1] != table.shape[-1]:
        raise ValueError(
            f"Button vector width {vecs.shape[-1]} does not match action_table width {table.shape[-1]}"
        )

    if button_weights is None:
        if table.shape[-1] == len(DEFAULT_BUTTON_PRIORITY_WEIGHTS):
            weights = DEFAULT_BUTTON_PRIORITY_WEIGHTS
        else:
            weights = np.ones(table.shape[-1], dtype=np.float32)
    else:
        weights = np.asarray(button_weights, dtype=np.float32)

    # Vectorized weighted L1 mismatch: (N, num_actions)
    mismatch = np.abs(vecs[:, None, :] - table[None, :, :])
    costs = (mismatch * weights[None, None, :]).sum(axis=-1)
    return np.argmin(costs, axis=-1).astype(np.int64)


def _mirror_button_vector(vec: Sequence[int], swap_pairs: Iterable[tuple]) -> tuple:
    mirrored = list(vec)
    for left_idx, right_idx in swap_pairs:
        if left_idx < len(mirrored) and right_idx < len(mirrored):
            mirrored[left_idx], mirrored[right_idx] = mirrored[right_idx], mirrored[left_idx]
    return tuple(mirrored)


def build_horizontal_flip_map(
    action_table: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[int, int]:
    """
    Derive the exact action-index permutation for horizontal frame mirroring
    from the given action table.
    """
    table = UNIVERSAL_ACTION_VECTORS if action_table is None else action_table
    if not table:
        return {}

    num_buttons = len(table[0])
    if num_buttons == 7:
        swap_pairs = SEVEN_BUTTON_FLIP_PAIRS
    elif num_buttons == 3:
        swap_pairs = THREE_BUTTON_DEFEND_FLIP_PAIRS
    else:
        return {}

    vector_to_idx = {tuple(vec): idx for idx, vec in enumerate(table)}
    flip_map: Dict[int, int] = {}
    for idx, vec in enumerate(table):
        mirrored = _mirror_button_vector(vec, swap_pairs)
        mirrored_idx = vector_to_idx.get(mirrored)
        if mirrored_idx is not None and mirrored_idx != idx:
            flip_map[idx] = mirrored_idx
    return flip_map

