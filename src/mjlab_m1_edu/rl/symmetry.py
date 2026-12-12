"""Left-right reflection for the M1_EDU 18-slot velocity policy."""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDict

ACTOR_OBS_DIM = 63
CRITIC_OBS_DIM = 66
ACTION_DIM = 18

# Swap left/right leg and arm blocks in policy joint order.
_LEG_SWAP = (6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5)
_ARM_SWAP = (15, 16, 17, 12, 13, 14)
_JOINT_SWAP = _LEG_SWAP + _ARM_SWAP
# Pitch coordinates preserve sign; roll and yaw coordinates reverse sign.


_JOINT_SIGNS = (-1.0, -1.0, 1.0, 1.0, 1.0, -1.0) * 2 + (1.0, -1.0, -1.0) * 2

SYMMETRY_CFG: dict[str, Any] = {
    "use_data_augmentation": True,
    "use_mirror_loss": True,
    "mirror_loss_coeff": 0.10,
    "data_augmentation_func": "mjlab_m1_edu.rl.symmetry:m1_edu_symmetry",
}


def _mirror_joint_block(values: torch.Tensor) -> torch.Tensor:
    permutation = torch.tensor(_JOINT_SWAP, dtype=torch.long, device=values.device)
    signs = values.new_tensor(_JOINT_SIGNS)
    return values.index_select(-1, permutation) * signs


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    if actions.shape[-1] != ACTION_DIM:
        raise ValueError(
            f"expected actions[..., {ACTION_DIM}], got {tuple(actions.shape)}"
        )
    return _mirror_joint_block(actions)


def mirror_actor_observations(obs: torch.Tensor) -> torch.Tensor:
    if obs.shape[-1] != ACTOR_OBS_DIM:
        raise ValueError(
            f"expected actor obs[..., {ACTOR_OBS_DIM}], got {tuple(obs.shape)}"
        )
    # actor = ang(3) + grav(3) + q(18) + dq(18) + action(18) + cmd(3) = 63
    # Joint position and velocity use the same reflection.
    mirrored = obs.clone()
    mirrored[..., 0:3] *= obs.new_tensor((-1.0, 1.0, -1.0))
    mirrored[..., 3:6] *= obs.new_tensor((1.0, -1.0, 1.0))
    mirrored[..., 6:24] = _mirror_joint_block(obs[..., 6:24])
    mirrored[..., 24:42] = _mirror_joint_block(obs[..., 24:42])
    mirrored[..., 42:60] = _mirror_joint_block(obs[..., 42:60])
    # command=[vx, vy, wz]
    mirrored[..., 60] = obs[..., 60]
    mirrored[..., 61] = -obs[..., 61]
    mirrored[..., 62] = -obs[..., 62]
    return mirrored


def mirror_critic_observations(obs: torch.Tensor) -> torch.Tensor:
    if obs.shape[-1] not in (66, 72):
        raise ValueError(
            f"expected critic obs[..., 66 or 72], got {tuple(obs.shape)}"
        )
    # critic: base_lin_vel(3) + ang(3) + grav(3) + q(18) + dq(18) + action(18) + cmd(3) = 66
    # The critic additionally observes body linear velocity.
    mirrored = obs.clone()
    mirrored[..., 0:3] *= obs.new_tensor((1.0, -1.0, 1.0))
    mirrored[..., 3:6] *= obs.new_tensor((-1.0, 1.0, -1.0))
    mirrored[..., 6:9] *= obs.new_tensor((1.0, -1.0, 1.0))
    mirrored[..., 9:27] = _mirror_joint_block(obs[..., 9:27])
    mirrored[..., 27:45] = _mirror_joint_block(obs[..., 27:45])
    mirrored[..., 45:63] = _mirror_joint_block(obs[..., 45:63])
    mirrored[..., 63] = obs[..., 63]
    mirrored[..., 64] = -obs[..., 64]
    mirrored[..., 65] = -obs[..., 65]
    # Contact, sole height and air-time each exchange left/right without sign flips.
    if obs.shape[-1] == 72:
        mirrored[..., 66:72] = (
            obs[..., 66:72].reshape(*obs.shape[:-1], 3, 2).flip(-1).flatten(-2)
        )
    return mirrored


def m1_edu_symmetry(
    env: Any,
    obs: TensorDict | None,
    actions: torch.Tensor | None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    del env
    augmented_obs: TensorDict | None = None
    augmented_actions: torch.Tensor | None = None

    if obs is not None:
        actor = obs["actor"]
        critic = obs["critic"]
        augmented_obs = TensorDict(
            {
                "actor": torch.cat((actor, mirror_actor_observations(actor)), dim=0),
                "critic": torch.cat(
                    (critic, mirror_critic_observations(critic)), dim=0
                ),
            },
            batch_size=[actor.shape[0] * 2],
            device=actor.device,
        )

    if actions is not None:
        augmented_actions = torch.cat((actions, mirror_actions(actions)), dim=0)

    return augmented_obs, augmented_actions
