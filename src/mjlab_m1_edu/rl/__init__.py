# Import the runner lazily to avoid task-registration cycles.

from mjlab_m1_edu.rl.symmetry import (
    SYMMETRY_CFG,
    m1_edu_symmetry,
    mirror_actions,
    mirror_actor_observations,
    mirror_critic_observations,
)

__all__ = [
    "SYMMETRY_CFG",
    "m1_edu_symmetry",
    "mirror_actions",
    "mirror_actor_observations",
    "mirror_critic_observations",
]
