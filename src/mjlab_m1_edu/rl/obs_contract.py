"""Actor contract: angular velocity(3), gravity(3), q(18), dq(18), action(18), command(3).

Fourteen of eighteen action slots are executable; the head is excluded. Joint
position and velocity share a delayed frame. Velocity resolution is 0.0767 rad/s.
IMU gravity and gyro share mounting errors and packet holds, with no extra delay.
The critic adds true linear velocity (66 total) in the M1_EDU training environment."""

from __future__ import annotations

import math
from typing import Any

import torch

ACTOR_OBS_DIM = 63
ACTOR_ACTION_DIM = 18
RSL_OBS_EPS = 1.0e-2
POLICY_VERSION = "v343"
ACTION_FEEDBACK_MODES = ("raw", "mean2")
CHECKPOINT_SCHEMA_VERSION = 1


class M1_EDUCheckpointKey:
    """Keys shared by M1_EDU training checkpoints, playback and ONNX metadata."""

    SCHEMA_VERSION = "m1_edu_schema_version"
    POLICY_VERSION = "m1_edu_policy_version"
    PLAYBACK_ONLY = "m1_edu_playback_only"
    ACTION_FEEDBACK = "m1_edu_action_feedback"
    ACTION_FEEDBACK_MASK = "m1_edu_action_feedback_mask"
    ACTION_CONFIG = "m1_edu_action_config"
    ARM_TRAINING = "m1_edu_arm_training"
    COMMAND_ACCELERATION = "m1_edu_command_acceleration"
    COMMAND_LIMITS = "m1_edu_command_limits"
    ENVIRONMENT_STEPS = "m1_edu_environment_steps"
    FLAT_COURSE = "m1_edu_flat_course"
    FLAT_SLOW_STRAIGHTS = "m1_edu_flat_slow_straights"
    FRESH_GAIT_RECIPE = "m1_edu_fresh_gait_recipe"
    GAIT_SCHEDULE = "m1_edu_gait_schedule"
    HEADING_FEEDBACK = "m1_edu_heading_feedback"
    HIP_ARM_GROUP = "m1_edu_hip_arm_group"
    INITIALIZATION = "m1_edu_initialization"
    LANDING_XYZ_START_ITERATION = "m1_edu_landing_xyz_start_iteration"
    NOMINAL_FOOT_CONTACT = "m1_edu_nominal_foot_contact"
    ROBOT_PLANT = "m1_edu_robot_plant"
    TRAINING_LAYOUT = "m1_edu_training_layout"
    TRAINING_STATE = "m1_edu_training_state"


def policy_metadata(feedback_mode: str) -> dict[str, str | int]:
    """The same policy identity is written to both PT and ONNX."""
    if feedback_mode not in ACTION_FEEDBACK_MODES:
        raise ValueError(f"Unknown action feedback contract: {feedback_mode!r}")
    return {
        M1_EDUCheckpointKey.SCHEMA_VERSION: CHECKPOINT_SCHEMA_VERSION,
        M1_EDUCheckpointKey.POLICY_VERSION: POLICY_VERSION,
        M1_EDUCheckpointKey.ACTION_FEEDBACK: feedback_mode,
    }


def _checkpoint_metadata(state: dict[str, Any]) -> dict[str, Any]:
    infos = state.get("infos")
    return infos if isinstance(infos, dict) else {}


def checkpoint_infos(state: dict[str, Any]) -> dict[str, Any]:
    """Accept only explicitly versioned M1_EDU checkpoint metadata."""
    infos = _checkpoint_metadata(state)
    version = infos.get(M1_EDUCheckpointKey.SCHEMA_VERSION)
    if type(version) is not int or version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported M1_EDU checkpoint metadata schema {version!r}; "
            f"expected {CHECKPOINT_SCHEMA_VERSION}. Convert older checkpoints offline."
        )
    return infos


def checkpoint_command_acceleration(
    state: dict[str, Any],
) -> tuple[float, float, float]:
    """Validate command rates; historical checkpoints retain unfiltered commands."""
    rates = _checkpoint_metadata(state).get(
        M1_EDUCheckpointKey.COMMAND_ACCELERATION, (0.0, 0.0, 0.0)
    )
    if not isinstance(rates, (list, tuple)) or len(rates) != 3:
        raise ValueError(
            "Command acceleration must contain three nonnegative finite numbers"
        )
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in rates
    ):
        raise ValueError(
            "Command acceleration must contain three nonnegative finite numbers"
        )
    return tuple(float(value) for value in rates)


def checkpoint_feedback(state: dict[str, Any]) -> str:
    """Raw feedback remains the default when a converted checkpoint omits it."""
    mode = _checkpoint_metadata(state).get(M1_EDUCheckpointKey.ACTION_FEEDBACK, "raw")
    if mode not in ACTION_FEEDBACK_MODES:
        raise ValueError(f"Unknown action feedback contract: {mode!r}")
    return mode


def set_env_feedback(env: Any, mode: str) -> None:
    if mode not in ACTION_FEEDBACK_MODES:
        raise ValueError(f"Unknown action feedback contract: {mode!r}")
    for group in ("actor", "critic"):
        env.observation_manager.get_term_cfg(group, "actions").params[
            "feedback_mode"
        ] = mode


def assert_actor_obs_dim(state: dict[str, Any], path: str | None = None) -> None:
    sd = state.get("actor_state_dict", state)
    key = "obs_normalizer._std"
    if key not in sd:
        return
    n = int(sd[key].reshape(-1).numel())
    if n != ACTOR_OBS_DIM:
        where = f" ({path})" if path else ""
        raise RuntimeError(
            f"checkpoint 观测维 {n} ≠ {ACTOR_OBS_DIM}（无相位合同）{where}"
        )


def normalize_actor_obs(
    obs: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    return (obs - mean) / (std + RSL_OBS_EPS)
