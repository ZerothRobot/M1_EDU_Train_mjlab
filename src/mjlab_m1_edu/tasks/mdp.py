"""Phase-free velocity tracking for the M1_EDU biped."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch
from mjlab_m1_edu.tasks import forward_placement as placement
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import joint_pos_rel as _joint_pos_rel
from mjlab.envs.mdp import joint_vel_rel as _joint_vel_rel
from mjlab.envs.mdp.dr import geom_friction
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)
from mjlab.tasks.velocity.mdp import feet_swing_height as OfficialSwingHeight
from mjlab.tasks.velocity.mdp import feet_air_time as _official_feet_air_time
from mjlab.tasks.velocity.mdp import feet_clearance as _official_feet_clearance
from mjlab.tasks.velocity.mdp import track_linear_velocity as _official_track_linear_velocity
from mjlab.tasks.velocity.mdp import track_angular_velocity as _official_track_angular_velocity
from mjlab.tasks.velocity.mdp import variable_posture as _variable_posture
from mjlab.utils.buffers import CircularBuffer
from mjlab.utils.lab_api.math import (
    euler_xyz_from_quat,
    quat_apply,
    quat_apply_inverse,
    sample_uniform,
)

from mjlab_m1_edu.robot.m1_edu_constants import (
    FRESH_SUPPORT_RECIPES, HIP_GAIT_GROUPS, LANDING_RECIPES,
    CONTROLLED_ACTION_INDICES,
    FOOT_SOLE_SUPPORT_POINTS,
    M1_EDU_STAND_Z,
    NON_EXECUTABLE_ACTION_INDICES,
    POLICY_JOINT_NAMES,
    STAND_Z_FREE_BAND,
    STEPS_PER_ENV,
    WALK_CMD_THRESHOLD,
)
from mjlab_m1_edu.tasks.actions import limit_velocity_command, shoulder_pitch_scale_factor

# Serialized identifiers are retained for existing checkpoint compatibility.
GAIT_RECIPE = "landing_stop"
LANDING_STOP = True
SUPPORT_REFINEMENT = FRESH_SUPPORT = False
HIP_ARM_GROUP = "hip_gait"
HIP_GAIT = True
FLAT_COURSE = "b"
FLAT_TURN_ANCHORS = (.10, .12, .15, .20, .35)
FLAT_PLACEMENT_RAMP = (7000, 9500)
FLAT_LONG_WINDOW_S = 8.
HIP_GAIT_TURN_SUPPORT = False
TURN_PROGRESS = True
TURN_REFINEMENT = False
TURN_REFINEMENT_PARENT = 14999
TURN_REFINEMENT_RAMPS = {"straight": (250, 750), "rear": (750, 1250), "arc": (1250, 1500)}
TURN_LOW_SPIN_RANGE = (.004, .006)
TURN_PROGRESS_SHARE = .20
ACTION_FEEDBACK_MASK = tuple(range(12, 18)) if HIP_ARM_GROUP else NON_EXECUTABLE_ACTION_INDICES
LOAD_TURN = SUPPORT_REFINEMENT or FRESH_SUPPORT
SUPPORT_PARENT = 14999
if SUPPORT_REFINEMENT and GAIT_RECIPE != "landing_stop":
    raise ValueError("Support refinement requires the landing_stop mainline parent.")
PHASE_ARM = LANDING_STOP
STOP_ACCEL = .30  # m/s², measured joystick release ramp
STOP_SETTLE_S = .65
STOP_REPEAT_COST = .025  # per repeated valid touchdown during the stop transition
DESCENT_Z_SHARE = .18
E_WALK = GAIT_RECIPE == "rhoban_walk"
TURN_CREDIT_RAMP = (3500, 7000)
STRAIGHT_PATH_RAMP = (3500, 7000)
STRAIGHT_PATH_WINDOW_S = 1.0
STRAIGHT_PATH_MAX_COST = .06
ARM_SCORE_REFERENCE = math.radians(8.)
E_AIR_HEIGHT_SHARE = .40
STANCE_SPIN = LANDING_STOP or GAIT_RECIPE in ("descent_stance", "descent_stance_arm")
STANCE_ARM = LANDING_STOP or E_WALK or GAIT_RECIPE == "descent_stance_arm"
if not (STANCE_SPIN or E_WALK) and GAIT_RECIPE not in ("descent", "rhoban", "rhoban_clearance"):
    raise ValueError(f"Unknown gait recipe: {GAIT_RECIPE}")
RHOBAN_FOOT_REWARDS = E_WALK or GAIT_RECIPE in ("rhoban", "rhoban_clearance")
RHOBAN_CLEARANCE_RAMP = (500, 2500)
RHOBAN_SOLE_TARGETS_M = (.012, .016)
RHOBAN_SOLE_BLEND_AGE_S = (.04, .16)
RHOBAN_SOLE_DEFICIT_SCALE = .15
STANCE_SPIN_RAMP = (3500, 7000)
STANCE_SPIN_GAIN = 8.0
ARM_DENSE_RAMP = (7000, 10000)
ARM_DENSE_SHARE = .25
ARM_WALK_FILTER_S = .15

# Mean squared lever arm about the centre of the sampled sole footprint.
# The mirrored right sole has the same polar second moment.
_sole_x, _sole_y, _ = zip(*FOOT_SOLE_SUPPORT_POINTS[0], strict=True)
SOLE_RADIUS_SQ = sum(
    sum((x - sum(axis) / len(axis)) ** 2 for x in axis) / len(axis)
    for axis in (_sole_x, _sole_y)
)
AE_PARENT = None
AE_HEADING_REPAIR = AE_PARENT == 14000
AE_SECONDARY_START = 1250 if AE_HEADING_REPAIR else 1750
AE_ARM_START = 2000 if AE_HEADING_REPAIR else 2500
AE_ARM_CHECK = AE_ARM_START + 250
AE_LOW_SPIN_RANGE = (0.008, 0.012)
AE_LOW_SPIN_FRACTION = 0.25
_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# v253 reward parameters. Distances are meters, times are seconds.
FEET_DISTANCE_TARGET = 0.080
FEET_DISTANCE_DEADBAND = 0.006
FEET_DISTANCE_SWING_MARGIN = 0.012
FEET_DISTANCE_RELEASE_TIME_S = 0.18
FEET_DISTANCE_WEIGHT = -200.0
STRAIGHT_HIP_YAW_FREE_RAD = math.radians(3.0)
STRAIGHT_HIP_YAW_STD_RAD = math.radians(5.0)
# Foundation shoulder reference. Walking uses a separate cycle target.
SHOULDER_SWING_AMPLITUDE = 0.12
SHOULDER_SWING_FREQUENCY = 1.5
SHOULDER_SWING_MOMENT_TAU_S = 0.50
SHOULDER_SWING_CENTER = 0.30
SHOULDER_SWING_WEIGHT = -0.5
AIR_TIME_THRESHOLD_MIN = 0.125
AIR_TIME_THRESHOLD_MAX = 0.300
AIR_TIME_WEIGHT = 3.0
COMMAND_PROGRESS_WEIGHT = -1.0
PROGRESS_EMA_TAU_S = 0.20
PROGRESS_FLOOR_FRAC = 0.60
PROGRESS_CEIL_FRAC = 1.15
NO_PROGRESS_MAX_MULT = 2.0
FOOT_TARGET_HEIGHT_M = 0.022
FOOT_SWING_HEIGHT_WEIGHT = -0.25
LANDING_DOWN_SPEED_FREE = 0.18
LANDING_DOWN_SPEED_SCALE = 0.20
LANDING_HEIGHT_COST = 0.010  # Per completed swing, independent of policy dt.
LANDING_IMPACT_COST = 0.015
DESCENT_XY_RAMP_END = 11250
MIN_VALID_SWING_TIME_S = 0.125
MIN_DIRECTIONAL_STEP_AIR_S = 0.04
DIRECTIONAL_STEP_MIN_PROGRESS_M = 0.005
RESCUE_WIDTH_HOLD_S = 0.30
RESCUE_PENDING_TIMEOUT_S = 0.80
RESCUE_STEP_TIMEOUT_S = 1.20
UPRIGHT_STD_RAD = math.sqrt(0.1)
UPRIGHT_ROLL_STD_RAD = math.sqrt(0.1)
MOTION_COST_WEIGHT = -1.0
REQUEST_SPEED_COST = 0.05
STANDING_REQUEST_CURVATURE_COST = 0.20
UPRIGHT_TILT_DEADBAND_RAD = math.radians(5.0)
TARGET_ACCEL_COST = 0.02
ACTUAL_SPEED_COST = 2.0
SWING_ANKLE_TARGET_SPEED_RAD_S = 4.0
MOTION_INITIAL_SCALE = 0.20
_MOTION_FIXED_SCALE = None
# Require sustained air time and progress before ramping the motion cost.
QUALITY_AIR_MIN = 0.030
QUALITY_PROGRESS_MIN = 0.70
QUALITY_MIN_WALK_SPEED = 0.08
QUALITY_MAX_YAW_SPEED = 0.05
MOTION_READY_ITERATIONS = 100
MOTION_RAMP_ITERATIONS = 4000
JOINT_SPEED_SOFT_LIMITS = {
    "knee_pitch": 3.5, "hip_pitch": 3.0, "ankle_pitch": 2.5,
    "shoulder_pitch": 1.5, "hip_yaw": 1.5, "hip_roll": 1.5, "ankle_roll": 1.5,
}
JOINT_SPEED_GROUP_WEIGHTS = (
    # Weight knees and hips separately to reflect their different speed budgets.
    (("knee_pitch",), 0.30),
    (("hip_pitch",), 0.18),
    (("ankle_pitch",), 0.24),
    (("ankle_roll",), 0.12),
    (("hip_yaw", "hip_roll"), 0.06),
    (("shoulder_pitch",), 0.10),
)


# Convert simulated angular velocity to the hardware IMU axes.
_REAL_IMU_ANG_VEL_SIGN = (-1.0, -1.0, 1.0)


def base_ang_vel_real_imu(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Body angular velocity in the hardware IMU convention."""
    asset: Entity = env.scene[asset_cfg.name]
    ang_vel_b = asset.data.root_link_ang_vel_b
    sign = ang_vel_b.new_tensor(_REAL_IMU_ANG_VEL_SIGN)
    return ang_vel_b * sign


def foot_load_fraction(sensor, asset):
    """World-vertical reaction per foot, normalized by this robot's weight."""
    force_z = sensor.data.force[..., 2].abs()
    mass = asset.data.model.body_subtreemass[:, asset.data.indexing.root_body_id]
    return (force_z / (9.81 * mass[:, None])).clamp(0., 1.) * (sensor.data.found > 0)


def feet_slip_with_recovery(env: ManagerBasedRlEnv, sensor_name: str, command_name: str,
                            command_threshold: float = 0.01,
                            asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    recovery = recovery_state(env).active
    moving = torch.linalg.vector_norm(cmd[:, :2], dim=-1) + cmd[:, 2].abs() > command_threshold
    contact = env.scene[sensor_name].data.found > 0
    velocity = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2].norm(dim=-1)
    env.extras["log"]["Metrics/slip_velocity_mean"] = (
        (velocity * contact).sum() / contact.sum().clamp_min(1)
    )
    slip = (velocity.square() * contact).sum(-1) * (moving | recovery) * torch.where(recovery, 0.35, 1.0)
    if STANCE_SPIN:
        # Netforce is in world coordinates; the training floor is horizontal.
        load = foot_load_fraction(env.scene[sensor_name], asset)
        spin = asset.data.site_ang_vel_w[:, asset_cfg.site_ids, 2]
        translation = ((cmd[:, 0].abs() - .05) / .03).clamp(0., 1.)
        straight = ((.08 - cmd[:, 2].abs()) / .05).clamp(0., 1.)
        spin_cost = (load * spin.square()).sum(-1) * SOLE_RADIUS_SQ * STANCE_SPIN_GAIN
        eligible = translation * straight * ~rescue_exemption(env)
        spin_cost = spin_cost * eligible
        ramp = course_ramp(curriculum_iters(env), *STANCE_SPIN_RAMP)
        env.extras["log"]["Metrics/stance_spin_cost_full"] = spin_cost.mean()
        slip = slip + ramp * spin_cost
    return slip


def pinned_curriculum() -> bool:
    """Return whether fine-tuning uses the terminal curriculum."""
    return False


def curriculum_iters(env: ManagerBasedRlEnv) -> int:
    """Convert environment steps to PPO updates, honoring a pinned curriculum."""
    if pinned_curriculum():
        return 10**9
    return int(env.common_step_counter) // STEPS_PER_ITERATION


FOUNDATION_UPDATES = 10000
REFINEMENT_RAMP_END = 12500
TOTAL_UPDATES = 15000
ARM_CYCLE_TARGETS = ((3500, 4.), (7000, 6.), (10000, 8.), (11250, 12.), (12500, 15.))
ARM_CYCLE_REWARD_SCALE = 1.4
ARM_WEAKER_SWING_WEIGHT = 0.75
TURN_ALTERNATION_AIR_REWARD_FRACTION = 0.80
TURN_SUPPORT_GRACE_S = 0.65
TURN_SUPPORT_RAMP_S = 0.35
SLOW_TURN_MAX_YAW_RAD_S = 0.35
TURN_STREAK_COST_INITIAL = 0.10
TURN_STREAK_COST_INCREMENT = 0.05
TURN_STREAK_COST_MAX = 0.25


def course_ramp(iteration: int, start: int, end: int) -> float:
    return min(max((iteration - start) / (end - start), 0.0), 1.0)


def ae_ramp(env, start: int, end: int) -> float:
    if AE_PARENT is None:
        return 0.0
    return course_ramp(curriculum_iters(env) - AE_PARENT - 1, start, end)


def turn_refinement_gain(env, phase):
    if not TURN_REFINEMENT or phase not in getattr(env, "turn_refinement_enabled", ()):
        return 0.
    return course_ramp(curriculum_iters(env) - TURN_REFINEMENT_PARENT - 1, *TURN_REFINEMENT_RAMPS[phase])


@requires_model_fields("geom_friction")
def ae_ground_spin(env, env_ids, *, low_spin_range=AE_LOW_SPIN_RANGE, **params) -> None:
    """Keep the original material distribution and oversample low torsion."""
    geom_friction(env, env_ids, **params)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    subset = env_ids[torch.randperm(len(env_ids), device=env.device)[:int(len(env_ids) * AE_LOW_SPIN_FRACTION)]]
    if subset.numel():
        geom_friction(env, subset, **{**params, "ranges": low_spin_range})


def track_refinement_yaw(env, std: float, command_name: str,
                         asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    reward = _official_track_angular_velocity(env, std, command_name, asset_cfg)
    ramp = ae_ramp(env, 500, 750)
    if not ramp:
        return reward
    command = env.command_manager.get_command(command_name)
    straight = ((.08 - command[:, 2].abs()) / .05).clamp(0., 1.)
    speed = ((command[:, 0].abs() - .12) / .06).clamp(0., 1.)
    gain = .30 * ramp * straight * speed * ~rescue_exemption(env)
    error = command[:, 2] - env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
    return reward * torch.exp(-gain * error.square() / std**2)


def soft_excess(error):
    return torch.sqrt(1. + error.clamp_min(0.).square()) - 1.


class straight_heading_drift:
    """Price sustained world-heading error while retaining the original rate reward."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        self.previous_yaw = torch.zeros(env.num_envs, device=env.device)
        self.yaw_error_rate = torch.zeros_like(self.previous_yaw)
        self.previous_direction = torch.zeros_like(self.previous_yaw)
        self.alpha = -math.expm1(-env.step_dt / .75)
        self.last_step = -1

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.previous_direction[ids] = 0.
        self.yaw_error_rate[ids] = 0.

    def __call__(self, env, std: float, command_name: str,
                 asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
        reward = _official_track_angular_velocity(env, std, command_name, asset_cfg)
        asset = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        speed = ((command[:, 0].abs() - .12) / .06).clamp(0., 1.)
        straight = ((.08 - command[:, 2].abs()) / .05).clamp(0., 1.)
        gate = speed * straight * ~rescue_exemption(env)
        if self.last_step != env.common_step_counter:
            _, _, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
            delta = yaw - self.previous_yaw
            yaw_rate = torch.atan2(delta.sin(), delta.cos()) / env.step_dt
            direction = command[:, 0].sign() * (gate > 0.)
            continuing = (direction != 0.) & (direction == self.previous_direction)
            filtered = torch.lerp(self.yaw_error_rate, yaw_rate - command[:, 2], self.alpha)
            self.yaw_error_rate.copy_(torch.where(continuing, filtered, 0.))
            self.previous_direction.copy_(direction)
            self.previous_yaw.copy_(yaw)
            self.last_step = env.common_step_counter
        cost = .04 * ae_ramp(env, 0, 250) * gate * (self.yaw_error_rate / .06).square().clamp_max(2.)
        env.extras["log"]["Metrics/straight_heading_rate_abs"] = (
            (self.yaw_error_rate.abs() * gate).sum() / gate.sum().clamp_min(1.)
        )
        env.extras["log"]["Metrics/straight_heading_drift_cost"] = cost.mean()
        return reward - cost


def active_tracking_turn(wz):
    return wz.abs() >= .10 if FLAT_COURSE else wz.abs() > .15


def signed_turn_progress(signed_rate, command_magnitude):
    denominator = command_magnitude.clamp_min(.10 if FLAT_COURSE else .15)
    return (1. - (signed_rate / denominator - 1.).abs()).clamp(0., 1.)


def paired_turn_tracking(tracking, signed_rate, command_magnitude, pair_age_s, blend):
    # Bounded per second. More touchdown events cannot increase the maximum.
    progress = signed_turn_progress(signed_rate, command_magnitude)
    recent_pair = ((.75 - pair_age_s) / .35).clamp(0., 1.)
    return torch.lerp(tracking, progress * (.60 + .40 * recent_pair), blend)


class lateral_displacement_tracking:
    """Blend signed displacement over a short entry-heading window into linear tracking."""

    def __init__(self, cfg, env):
        self.origin = torch.zeros((env.num_envs, 2), device=env.device)
        self.heading = torch.zeros_like(self.origin[:, 0])
        self.request = torch.zeros_like(self.heading)
        self.frames = torch.zeros_like(self.heading, dtype=torch.long)
        self.window = max(1, round(.60 / env.step_dt))

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.request[ids] = 0.
        self.frames[ids] = 0

    def __call__(self, env, std, command_name, asset_cfg=_DEFAULT_ASSET_CFG):
        reward = _official_track_linear_velocity(env, std, command_name, asset_cfg)
        gain = course_ramp(curriculum_iters(env), *TURN_CREDIT_RAMP)
        if not gain:
            return reward
        cmd = env.command_manager.get_command(command_name)
        body = env.scene[asset_cfg.name].data
        yaw = euler_xyz_from_quat(body.root_link_quat_w)[2]
        pos = body.root_link_pos_w[:, :2]
        active = (cmd[:, 1].abs() > .03) & (cmd[:, 0] == 0.) & (cmd[:, 2] == 0.)
        active &= ~rescue_exemption(env)
        start = ~active | (self.request != cmd[:, 1]) | (self.frames >= self.window)
        self.origin.copy_(torch.where(start[:, None], pos, self.origin))
        self.heading.copy_(torch.where(start, yaw, self.heading))
        self.frames.copy_(torch.where(start, 0, self.frames + 1))
        self.request.copy_(torch.where(active, cmd[:, 1], 0.))
        delta = pos - self.origin
        side = delta[:, 1] * self.heading.cos() - delta[:, 0] * self.heading.sin()
        elapsed = self.frames * env.step_dt
        ratio = side * cmd[:, 1].sign() / (elapsed * cmd[:, 1].abs()).clamp_min(.001)
        score = (1. - (ratio - 1.).abs()).clamp(0., 1.) * ((yaw-self.heading).cos().clamp_min(0.) ** 4)
        return torch.lerp(reward, score, .15 * gain * active * (elapsed >= .12))


class straight_path_tracking:
    """Charge displacement perpendicular to the entry heading and net yaw over a local window."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        self.origin = torch.zeros((env.num_envs, 2), device=env.device)
        self.heading = torch.zeros_like(self.origin[:, 0])
        self.direction = torch.zeros_like(self.heading)
        self.frames = torch.zeros_like(self.direction, dtype=torch.long)
        self.window = max(1, round(STRAIGHT_PATH_WINDOW_S / env.step_dt))
        if TURN_PROGRESS:
            self.turn_direction = self.direction.clone()
            self.turn_yaw = self.direction.clone()
            self.turn_rate = self.direction.clone()
            self.turn_alpha = 1. - math.exp(-env.step_dt / .35)
        if HIP_GAIT_TURN_SUPPORT or FLAT_COURSE:
            self.turn_load_bias = self.direction.clone()
            self.load_alpha = -math.expm1(-env.step_dt / .65)
        if TURN_REFINEMENT or HIP_GAIT:
            self.straight_previous_yaw = self.direction.clone()
            self.straight_mean_rate = self.direction.clone()
        if FRESH_SUPPORT or HIP_GAIT:
            self.long_heading = self.heading.clone()
            self.long_frames = self.frames.clone()
            self.long_window = round((FLAT_LONG_WINDOW_S if FLAT_COURSE else 3.) / env.step_dt)
            if FLAT_COURSE:
                self.long_origin = self.origin.clone()
        self.last_step = -1
        self.cost = torch.zeros_like(self.heading)

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.direction[ids] = 0.
        self.frames[ids] = 0
        self.cost[ids] = 0.
        if HIP_GAIT_TURN_SUPPORT or FLAT_COURSE:
            self.turn_load_bias[ids] = 0.
        if TURN_PROGRESS:
            self.turn_direction[ids] = 0.
            self.turn_rate[ids] = 0.

    def __call__(self, env, std: float, command_name: str,
                 asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
        reward = _official_track_angular_velocity(env, std, command_name, asset_cfg)
        iteration = curriculum_iters(env)
        if TURN_PROGRESS and iteration >= TURN_CREDIT_RAMP[0]:
            cmd = env.command_manager.get_command(command_name)
            wz = cmd[:, 2]
            active = (cmd[:, :2] == 0.).all(-1) & active_tracking_turn(wz) & ~rescue_exemption(env)
            mode = wz.sign() * active
            if FLAT_COURSE:
                arc = (cmd[:, 0].abs() >= .06) & (cmd[:, 1] == 0.) & active_tracking_turn(wz) & ~rescue_exemption(env)
                # Distinct history for pure turn, forward arc and reverse arc.
                mode = torch.where(arc, wz.sign() * torch.where(cmd[:, 0] > 0., 2., 3.), mode)
            yaw = euler_xyz_from_quat(env.scene[asset_cfg.name].data.root_link_quat_w)[2]
            delta = yaw - self.turn_yaw
            measured = torch.atan2(delta.sin(), delta.cos()) * mode.sign() / env.step_dt
            same_mode = (mode != 0.) & (mode == self.turn_direction)
            continuing = active & same_mode
            self.turn_rate = torch.where(same_mode, torch.lerp(self.turn_rate, measured, self.turn_alpha), 0.)
            self.turn_yaw.copy_(yaw)
            self.turn_direction.copy_(mode)
            landing = env.reward_manager.get_term_cfg("landing_peak_height_error").func
            age = (env.common_step_counter - landing.last_turn_pair_step) * env.step_dt
            share = TURN_PROGRESS_SHARE * course_ramp(iteration, *TURN_CREDIT_RAMP)
            turn_gain = course_ramp(iteration - SUPPORT_PARENT - 1, 0, 500) if HIP_GAIT_TURN_SUPPORT else 0.
            if FLAT_COURSE:
                turn_gain = course_ramp(iteration, *TURN_CREDIT_RAMP)
            if turn_gain:
                # Filter over multiple steps: a normal single-support peak is expected.
                load = foot_load_fraction(env.scene[landing.sensor_name], env.scene[asset_cfg.name])
                bias = torch.lerp(self.turn_load_bias, load[:, 0] - load[:, 1], self.load_alpha)
                self.turn_load_bias.copy_(torch.where(continuing, bias, 0.))
                share += .20 * turn_gain
            reward = torch.where(continuing, paired_turn_tracking(reward, self.turn_rate, wz.abs(), age, share), reward)
            if turn_gain:
                excess = ((self.turn_load_bias.abs() - .30) / .50).clamp(0., 1.)
                reward -= .12 * turn_gain * excess.square() * continuing
            if FLAT_COURSE:
                progress = signed_turn_progress(self.turn_rate, wz.abs())
                reward = torch.lerp(reward, progress, .10 * turn_gain * arc * same_mode)
        arc_gain = turn_refinement_gain(env, "arc")
        if arc_gain > 0.:
            cmd = env.command_manager.get_command(command_name)
            arc = (cmd[:, 0].abs() >= .08) & (cmd[:, 1] == 0.) & active_tracking_turn(cmd[:, 2])
            arc &= ~rescue_exemption(env)
            error = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2] - cmd[:, 2]
            reward = torch.lerp(reward, reward * torch.exp(-(error / .16).square()), .125 * arc_gain * arc)
        gain = course_ramp(iteration, *STRAIGHT_PATH_RAMP)
        if gain == 0.:
            return reward
        if self.last_step != env.common_step_counter:
            robot = env.scene[asset_cfg.name].data
            _, _, yaw = euler_xyz_from_quat(robot.root_link_quat_w)
            xy = robot.root_link_pos_w[:, :2]
            cmd = env.command_manager.get_command(command_name)
            straight_gain = turn_refinement_gain(env, "straight")
            speed = cmd[:, 0].abs()
            base_gate = (speed >= .12).float()
            gate = torch.lerp(base_gate, ((speed - .08) / .04).clamp(0., 1.), straight_gain)
            if HIP_GAIT:
                straight_gain = 1.
                start_speed = .03 if FLAT_COURSE else .06
                gate = ((speed - start_speed) / (.12 - start_speed)).clamp(0., 1.)
            active = (gate > 0.) & (cmd[:, 1:].abs().amax(-1) < .001)
            if HIP_GAIT:
                active &= env.command_manager.get_term(command_name).stop_remaining <= 0.
            direction = cmd[:, 0].sign() * (active & ~rescue_exemption(env))
            continuing = (direction != 0.) & (direction == self.direction)
            start = ~continuing | (self.frames >= self.window)
            self.origin.copy_(torch.where(start[:, None], xy, self.origin))
            self.heading.copy_(torch.where(start, yaw, self.heading))
            delta = xy - self.origin
            lateral = delta[:, 1] * self.heading.cos() - delta[:, 0] * self.heading.sin()
            angle = yaw - self.heading
            yaw_error = torch.atan2(angle.sin(), angle.cos())
            penalty = .5 * ((lateral / .025).square().clamp_max(1.)
                            + (yaw_error / .12).square().clamp_max(1.))
            if FRESH_SUPPORT or HIP_GAIT:
                restart = ~continuing | (self.long_frames >= self.long_window)
                self.long_heading.copy_(torch.where(restart, yaw, self.long_heading))
                angle_long = yaw - self.long_heading
                net_yaw = torch.atan2(angle_long.sin(), angle_long.cos())
                if FLAT_COURSE:
                    self.long_origin.copy_(torch.where(restart[:, None], xy, self.long_origin))
                    displacement = xy - self.long_origin
                    cross = displacement[:, 1] * self.long_heading.cos() - displacement[:, 0] * self.long_heading.sin()
                    yaw_sq = (net_yaw / math.radians(10.)).square()
                    cross_sq = (cross / .05).square()
                    long_cost = .5 * (yaw_sq / (1. + yaw_sq) + cross_sq / (1. + cross_sq))
                else:
                    long_cost = (net_yaw / .24).square().clamp_max(1.)
                penalty = torch.lerp(penalty, long_cost, .25)
                self.long_frames.copy_(torch.where(restart, 1, self.long_frames + 1))
            if TURN_REFINEMENT or HIP_GAIT:
                step_angle = yaw - self.straight_previous_yaw
                rate = torch.atan2(step_angle.sin(), step_angle.cos()) / env.step_dt
                filtered = torch.lerp(self.straight_mean_rate, rate, self.turn_alpha)
                oscillation = ((rate - filtered).abs() - .10).clamp_min(0.) / .40
                self.straight_previous_yaw.copy_(yaw)
                self.straight_mean_rate.copy_(torch.where(continuing, filtered, 0.))
                penalty = torch.lerp(penalty, (penalty + .2 * oscillation.square().clamp_max(1.)).clamp_max(1.), straight_gain)
            self.cost.copy_(STRAIGHT_PATH_MAX_COST * gain * penalty * gate * continuing)
            self.direction.copy_(direction)
            self.frames.copy_(torch.where(start, 1, self.frames + 1))
            self.last_step = env.common_step_counter
        env.extras["log"]["Metrics/straight_path_cost"] = self.cost.mean()
        return reward - self.cost


def fresh_gait_progress(env) -> float:
    return min(max((curriculum_iters(env) - 2000) / 3000, 0.0), 1.0)


def arm_cycle_target(elapsed: float, targets=ARM_CYCLE_TARGETS) -> float:
    for (start, low), (end, high) in zip(targets, targets[1:]):
        if elapsed <= end:
            return math.radians(low + (high - low) * max(0.0, elapsed - start) / (end - start))
    return math.radians(targets[-1][1])


def refinement_progress(iters: int) -> float:
    return min(max((iters - FOUNDATION_UPDATES)
                   / (REFINEMENT_RAMP_END - FOUNDATION_UPDATES), 0.0), 1.0)


def gait_schedule(iters: int) -> dict[str, float]:
    """Preserve shoulder authority course; preserve the flat-ground reward schedule."""
    progress = refinement_progress(iters)
    return dict(amplitude=.12 + .23 * progress,
                shoulder_scale=.18 + .27 * progress,
                shoulder_speed=1.5 + 1.5 * progress, shoulder_accel=30.0)


def fell_over_tilt(
    env: ManagerBasedRlEnv,
    minimum_height: float = 0.15,
    min_tilt: float = 1.0472,
    open_iters: int = 3000,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Check height at every step and enable the tilt check after open_iters."""
    asset: Entity = env.scene[asset_cfg.name]
    z = asset.data.root_link_pos_w[:, 2]
    roll, pitch, _ = euler_xyz_from_quat(asset.data.root_link_quat_w)
    tilt = torch.maximum(roll.abs(), pitch.abs())
    gated = curriculum_iters(env) >= int(open_iters)
    return (z < float(minimum_height)) | ((tilt > float(min_tilt)) & gated)


# Iteration, world x/y velocity kick, yaw/tilt angular velocity kick.
PUSH_CURRICULUM_KEYFRAMES: tuple[tuple[int, float, float, float, float], ...] = (
    (0, 0.00, 0.00, 0.00, 0.00),
    (500, 0.10, 0.05, 0.06, 0.00),
    (2_500, 0.18, 0.10, 0.14, 0.00),
    (5_500, 0.26, 0.16, 0.22, 0.00),
    (9_000, 0.30, 0.20, 0.26, 0.00),
    (TOTAL_UPDATES, 0.30, 0.20, 0.26, 0.00),
)
PUSH_INTERVAL_S = (1.2, 2.5)


def push_velocity_range(
    x: float, y: float, yaw: float, tilt: float
) -> dict[str, tuple[float, float]]:
    """Map push magnitudes to velocity ranges in the event configuration."""
    return {
        "x": (-x, x),
        "y": (-y, y),
        "yaw": (-yaw, yaw),
        "roll": (-tilt, tilt),
        "pitch": (-tilt, tilt),
    }


def push_magnitudes(iters: int) -> tuple[float, float, float, float]:
    """Interpolate the maximum push magnitudes at a training update."""
    frames = PUSH_CURRICULUM_KEYFRAMES
    if iters <= frames[0][0]:
        return frames[0][1:]
    for (i0, *lo), (i1, *hi) in itertools.pairwise(frames):
        if iters <= i1:
            t = (iters - i0) / (i1 - i0)
            return tuple(a + (b - a) * t for a, b in zip(lo, hi))
    return frames[-1][1:]

# One encoder count per 50 Hz sample, in rad/s.
JOINT_VEL_QUANTUM = 0.0767

STEPS_PER_ITERATION = STEPS_PER_ENV


def _upright_gravity_xy(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Return the unit gravity vector in body coordinates, shape [B, 3]."""
    asset: Entity = env.scene[asset_cfg.name]
    if asset_cfg.body_ids:
        body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
    else:
        body_quat_w = asset.data.root_link_quat_w
    g = quat_apply_inverse(body_quat_w, asset.data.gravity_vec_w)
    return g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)


class _RecoveryState:
    """Reward-only push context, shared by all recovery exemptions."""

    minimum_recovery_s = 0.20
    stable_confirmation_s = 0.15
    maximum_recovery_s = 0.80
    recovery_scale = 0.35

    def __init__(self, env: ManagerBasedRlEnv) -> None:
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.elapsed = torch.zeros(env.num_envs, device=env.device)
        self.stable_elapsed = torch.zeros_like(self.elapsed)
        self.push_age = torch.full_like(self.elapsed, RESCUE_STEP_TIMEOUT_S)
        self.completed_duration_sum = torch.zeros((), device=env.device)
        self.completed_count = torch.zeros((), device=env.device)
        self.last_counter: int | None = None

    def reset(self, env_ids: torch.Tensor | slice) -> None:
        self.active[env_ids] = False
        self.elapsed[env_ids] = 0.0
        self.stable_elapsed[env_ids] = 0.0
        self.push_age[env_ids] = RESCUE_STEP_TIMEOUT_S

    def mark_push(self, env_ids: torch.Tensor) -> None:
        self.active[env_ids] = True
        self.elapsed[env_ids] = 0.0
        self.stable_elapsed[env_ids] = 0.0
        self.push_age[env_ids] = 0.0

    def blend(self) -> torch.Tensor:
        """Push relief, fading continuously to zero at either recovery exit."""
        time = (self.elapsed / self.maximum_recovery_s).clamp(0.0, 1.0)
        stable = (self.stable_elapsed / self.stable_confirmation_s).clamp(0.0, 1.0)
        time = time.square() * (3.0 - 2.0 * time)
        stable = stable.square() * (3.0 - 2.0 * stable)
        return self.active * (1.0 - time) * (1.0 - stable)

    def update(self, env: ManagerBasedRlEnv, command_name: str = "twist") -> None:
        counter = getattr(env, "common_step_counter", None)
        if counter is not None and self.last_counter == int(counter):
            return
        self.last_counter = None if counter is None else int(counter)
        self.push_age = (self.push_age + env.step_dt).clamp_max(RESCUE_STEP_TIMEOUT_S)
        if not self.active.any():
            return
        asset = env.scene["robot"]
        command = env.command_manager.get_command(command_name)
        linear_error = torch.linalg.vector_norm(
            asset.data.root_link_lin_vel_b[:, :2] - command[:, :2], dim=-1
        )
        yaw_error = (asset.data.root_link_ang_vel_b[:, 2] - command[:, 2]).abs()
        roll, pitch, _ = euler_xyz_from_quat(asset.data.root_link_quat_w)
        stable = (
            (linear_error < 0.12) & (yaw_error < 0.20)
            & (torch.maximum(roll.abs(), pitch.abs()) < math.radians(10.0))
        )
        self.elapsed += self.active.float() * env.step_dt
        self.stable_elapsed = torch.where(
            self.active & stable, self.stable_elapsed + env.step_dt, 0.0
        )
        finished = self.active & (
            (self.elapsed >= self.maximum_recovery_s - 1e-6)
            | ((self.elapsed >= self.minimum_recovery_s - 1e-6)
               & (self.stable_elapsed >= self.stable_confirmation_s - 1e-6))
        )
        self.completed_duration_sum += self.elapsed[finished].sum()
        self.completed_count += finished.sum()
        if hasattr(env, "extras"):
            env.extras["log"]["Metrics/recovery_duration_mean"] = (
                self.completed_duration_sum / self.completed_count.clamp_min(1)
            )
        self.active &= ~finished


def recovery_state(env: ManagerBasedRlEnv) -> _RecoveryState:
    state = getattr(env, "_recovery_state", None)
    if state is None:
        state = _RecoveryState(env)
        env._recovery_state = state
    return state


def recovery_balance_enabled() -> bool:
    return False


def track_linear_velocity_with_recovery(
    env: ManagerBasedRlEnv, std: float, command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Relax commanded xy tracking during pushes, preserving vertical stability."""
    recovery = recovery_state(env)
    recovery.update(env, command_name)
    alpha = 1.0 - 0.5 * recovery.blend()
    velocity = env.scene[asset_cfg.name].data.root_link_lin_vel_b
    command = env.command_manager.get_command(command_name)
    xy = torch.exp(-(command[:, :2] - velocity[:, :2]).square().sum(-1) / std**2)
    vertical = torch.exp(-velocity[:, 2].square() / std**2)
    env.extras["log"]["Metrics/recovery_command_scale"] = alpha.mean()
    return (1.0 - alpha + alpha * xy) * vertical


def track_angular_velocity_with_recovery(
    env: ManagerBasedRlEnv, std: float, command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Relax yaw-command tracking without relaxing roll/pitch-rate stability."""
    recovery = recovery_state(env)
    recovery.update(env, command_name)
    alpha = 1.0 - 0.5 * recovery.blend()
    velocity = env.scene[asset_cfg.name].data.root_link_ang_vel_b
    command = env.command_manager.get_command(command_name)
    yaw = torch.exp(-(command[:, 2] - velocity[:, 2]).square() / std**2)
    body = torch.exp(-velocity[:, :2].square().sum(-1) / std**2)
    return (1.0 - alpha + alpha * yaw) * body


def rescue_exemption(env: ManagerBasedRlEnv) -> torch.Tensor:
    state = recovery_state(env)
    tracker = directional_step_state(env)
    return (
        state.active | tracker.interrupted_swing.any(dim=-1)
        | tracker.rescue_window_active
    )


class _DirectionalStepTracker:
    """One shared lift/touchdown tracker for direction-valid steps and rescues."""

    def __init__(self, env: ManagerBasedRlEnv) -> None:
        self.env = env
        self.num_envs = env.num_envs
        self.device = env.device
        self.step_dt = env.step_dt
        self.prev_airborne = torch.zeros(
            (self.num_envs, 2), dtype=torch.bool, device=self.device
        )
        self.lift_pos_body = torch.zeros(
            (self.num_envs, 2, 2), device=self.device
        )
        self.lift_direction = torch.zeros_like(self.lift_pos_body)
        self.direction_active = torch.zeros_like(self.prev_airborne)
        self.landing = torch.zeros_like(self.prev_airborne)
        self.valid_landing = torch.zeros_like(self.prev_airborne)
        self.directional_landing = torch.zeros_like(self.prev_airborne)
        self.rescue_pending = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.rescue_window_active = torch.zeros_like(self.rescue_pending)
        self.rescue_pending_s = torch.zeros(self.num_envs, device=self.device)
        self.rescue_window_s = torch.zeros_like(self.rescue_pending_s)
        self.push_direction = torch.zeros((self.num_envs, 2), device=self.device)
        self.interrupted_swing = torch.zeros_like(self.prev_airborne)
        self.interrupted_landing = torch.zeros_like(self.prev_airborne)
        self.last_update_counter: int | None = None

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.prev_airborne[env_ids] = False
        self.lift_pos_body[env_ids] = 0.0
        self.lift_direction[env_ids] = 0.0
        self.direction_active[env_ids] = False
        self.landing[env_ids] = False
        self.valid_landing[env_ids] = False
        self.directional_landing[env_ids] = False
        self.rescue_pending[env_ids] = False
        self.rescue_window_active[env_ids] = False
        self.rescue_pending_s[env_ids] = 0.0
        self.rescue_window_s[env_ids] = 0.0
        self.push_direction[env_ids] = 0.0
        self.interrupted_swing[env_ids] = False
        self.interrupted_landing[env_ids] = False

    def mark_push(
        self,
        env_ids: torch.Tensor,
        direction_body_xy: torch.Tensor | None = None,
    ) -> None:
        if len(env_ids) == 0:
            return
        ids = env_ids.to(device=self.device, dtype=torch.long)
        recovery_state(self.env).mark_push(ids)
        if direction_body_xy is None:
            direction = torch.zeros((len(ids), 2), device=self.device)
        else:
            direction = direction_body_xy.to(self.device)
        norm = torch.linalg.vector_norm(direction, dim=-1)
        self.rescue_window_active[ids] = False
        self.rescue_window_s[ids] = 0.0
        self.push_direction[ids] = direction / norm.clamp_min(1e-6).unsqueeze(-1)
        # Pure yaw pushes also permit rescue steps; xy projection is optional.
        self.rescue_pending[ids] = True
        self.rescue_pending_s[ids] = RESCUE_PENDING_TIMEOUT_S
        self.interrupted_swing[ids] = self.prev_airborne[ids]

    def _foot_positions_body(
        self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids]
        relative_w = foot_pos_w - asset.data.root_link_pos_w[:, None, :]
        root_quat = asset.data.root_link_quat_w[:, None, :].expand(
            -1, relative_w.shape[1], -1
        )
        return quat_apply_inverse(root_quat, relative_w)[..., :2]

    def update(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        command_threshold: float,
        minimum_swing_time: float,
    ) -> None:
        counter = getattr(env, "common_step_counter", None)
        if counter is not None and self.last_update_counter == int(counter):
            return
        self.last_update_counter = None if counter is None else int(counter)
        recovery = recovery_state(env)
        recovery.update(env, command_name)
        self.rescue_pending_s = torch.clamp(
            self.rescue_pending_s - self.step_dt, min=0.0
        )
        self.rescue_window_s = torch.clamp(
            self.rescue_window_s - self.step_dt, min=0.0
        )
        self.interrupted_swing &= (
            recovery.push_age < RESCUE_STEP_TIMEOUT_S
        )[:, None]
        self.rescue_pending &= (
            (self.rescue_pending_s > 0.0) | self.interrupted_swing.any(dim=-1)
        )
        self.rescue_window_active = self.rescue_window_s > 0.0

        sensor = env.scene[sensor_name]
        current_air_time = sensor.data.current_air_time
        last_air_time = sensor.data.last_air_time
        assert current_air_time is not None and last_air_time is not None
        assert current_air_time.shape == self.prev_airborne.shape
        assert current_air_time.shape[1] == 2
        airborne = current_air_time > 0.0
        lifted = airborne & ~self.prev_airborne
        touched_down = ~airborne & self.prev_airborne
        # Only a step actually interrupted/started during a real push is latched.
        self.interrupted_swing |= lifted & recovery.active[:, None]
        self.interrupted_landing = touched_down & self.interrupted_swing
        self.landing = touched_down
        self.valid_landing = torch.zeros_like(touched_down)
        self.directional_landing = torch.zeros_like(touched_down)

        command = env.command_manager.get_command(command_name)
        assert command is not None
        command_xy = command[:, :2]
        command_xy_norm = torch.linalg.vector_norm(command_xy, dim=-1)
        command_norm = command_xy_norm + torch.abs(command[:, 2])
        direction_active = command_xy_norm > float(command_threshold)
        command_active = command_norm > float(command_threshold)
        direction = command_xy / command_xy_norm.clamp_min(1e-6).unsqueeze(-1)

        if lifted.any():
            foot_pos_body = self._foot_positions_body(env, asset_cfg)
            self.lift_pos_body[lifted] = foot_pos_body[lifted]
            self.lift_direction[lifted] = direction[:, None, :].expand(
                -1, 2, -1
            )[lifted]
            self.direction_active[lifted] = direction_active[:, None].expand(
                -1, 2
            )[lifted]

        if touched_down.any():
            foot_pos_body = self._foot_positions_body(env, asset_cfg)
            displacement = foot_pos_body - self.lift_pos_body
            progress = torch.sum(
                displacement * self.lift_direction, dim=-1
            )
            # last_air_time persists into the next swing; count it only at touchdown.
            directional_valid = (
                touched_down
                & self.direction_active
                & (last_air_time >= MIN_DIRECTIONAL_STEP_AIR_S)
                & (progress >= DIRECTIONAL_STEP_MIN_PROGRESS_M)
            )
            turn_valid = (
                touched_down
                & command_active[:, None]
                & ~self.direction_active
                & (last_air_time >= float(minimum_swing_time))
            )
            raw_valid = directional_valid | turn_valid
            self.directional_landing = directional_valid
            self.valid_landing = raw_valid


            rescue_progress = torch.sum(
                displacement * self.push_direction[:, None, :], dim=-1
            )
            rescue = (
                touched_down
                & self.rescue_pending[:, None]
                & (last_air_time >= MIN_DIRECTIONAL_STEP_AIR_S)
                & ((rescue_progress >= DIRECTIONAL_STEP_MIN_PROGRESS_M)
                   | (self.push_direction.norm(dim=-1) < 1e-6)[:, None])
            )
            rescue_env = rescue.any(dim=-1)
            if rescue_env.any():
                self.rescue_pending[rescue_env] = False
                self.rescue_pending_s[rescue_env] = 0.0
                self.rescue_window_active[rescue_env] = True
                self.rescue_window_s[rescue_env] = RESCUE_WIDTH_HOLD_S
        self.interrupted_swing &= ~touched_down
        self.prev_airborne = airborne

def directional_step_state(env: ManagerBasedRlEnv) -> _DirectionalStepTracker:
    state = getattr(env, "_directional_step_state", None)
    if state is None:
        state = _DirectionalStepTracker(env)
        env._directional_step_state = state
    return state


class upright:
    """Score projected gravity against the target pitch and roll."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        del cfg, env

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        std: float,
        pitch: float = 0.0,
        roll_std: float | None = None,
        deadband: float = 0.0,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        g = _upright_gravity_xy(env, asset_cfg)
        error = g[:, :2] - g.new_tensor([math.sin(pitch), 0.0])
        if deadband > 0.0:
            error = torch.relu(error.abs() - math.sin(deadband))
        rs = float(std) if roll_std is None else float(roll_std)
        return torch.exp(-(error / error.new_tensor([std, rs])).square().sum(-1))

    def reset(self, env_ids: torch.Tensor) -> None:
        del env_ids


class speed_dependent_posture(_variable_posture):
    """Scale the posture reward by filtered crouch depth during forward and reverse walking."""

    height_time_constant_s = 0.06
    crouch_scale_m = 0.006

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self._height_ema = torch.zeros(
            env.num_envs, dtype=torch.float32, device=env.device
        )
        self._height_initialized = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self._height_alpha = 1.0 - math.exp(
            -float(env.step_dt) / self.height_time_constant_s
        )
        asset = env.scene[cfg.params["asset_cfg"].name]
        self.hip_yaw_ids = tuple(
            i for i, name in enumerate(asset.joint_names) if "hip_yaw" in name
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._height_initialized[env_ids] = False
        self._height_ema[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        std_standing,
        std_walking,
        std_running,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        walking_threshold: float = 0.5,
        running_threshold: float = 1.5,
    ) -> torch.Tensor:
        del std_standing, std_walking, std_running
        asset: Entity = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        recovery = recovery_state(env)
        recovery.update(env, command_name)
        speed = command[:, :2].norm(dim=-1) + command[:, 2].abs()
        moving = (speed > walking_threshold) | recovery.active
        std = torch.where(moving[:, None], self.std_walking, self.std_standing)
        std = torch.where((speed >= running_threshold)[:, None], self.std_running, std)
        error = asset.data.joint_pos[:, asset_cfg.joint_ids] - self.default_joint_pos[:, asset_cfg.joint_ids]
        posture_cost = (error / std).square().mean(dim=-1)
        posture_cost *= torch.where(recovery.active, recovery.recovery_scale, 1.0)
        reward = torch.exp(-posture_cost)
        height = asset.data.root_link_pos_w[:, 2]
        initialized = self._height_initialized
        self._height_ema = torch.where(
            initialized,
            self._height_ema
            + self._height_alpha * (height - self._height_ema),
            height,
        )
        self._height_initialized.fill_(True)

        walking = command[:, 0].abs() > float(walking_threshold)
        crouch = torch.relu(
            float(M1_EDU_STAND_Z - STAND_Z_FREE_BAND) - self._height_ema
        )
        height_cost = torch.square(crouch / self.crouch_scale_m)
        height_cost *= torch.where(recovery.active, recovery.recovery_scale, 1.0)
        height_score = torch.exp(-height_cost)
        reward = reward * torch.where(
            walking, height_score, torch.ones_like(height_score)
        )
        straight = walking & (command[:, 2].abs() <= WALK_CMD_THRESHOLD) & ~recovery.active
        hip_yaw = asset.data.joint_pos[:, self.hip_yaw_ids] - self.default_joint_pos[:, self.hip_yaw_ids]
        yaw_cost = (torch.relu(hip_yaw.abs() - STRAIGHT_HIP_YAW_FREE_RAD)
                    / STRAIGHT_HIP_YAW_STD_RAD).square().mean(dim=-1)
        reward *= torch.exp(-yaw_cost * straight.float())

        if hasattr(env, "extras"):
            log = env.extras["log"]
            log["Metrics/height_gate_score_mean"] = height_score.mean()
            log["Metrics/height_gate_ema_mean"] = self._height_ema.mean()
        return reward


class feet_distance_penalty:
    """Penalize lateral spacing above a dynamic limit that widens for push recovery."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        self.allowance = torch.zeros(
            (env.num_envs, 2), dtype=torch.float32, device=env.device
        )
        self.step_dt = env.step_dt

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.allowance[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        target_dist: float,
        deadband: float,
        command_name: str = "twist",
        command_threshold: float = WALK_CMD_THRESHOLD,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        tracker = directional_step_state(env)
        tracker.update(
            env,
            sensor_name=sensor_name,
            asset_cfg=asset_cfg,
            command_name=command_name,
            command_threshold=command_threshold,
            minimum_swing_time=MIN_VALID_SWING_TIME_S,
        )
        asset: Entity = env.scene[asset_cfg.name]
        foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids]
        delta_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
        body_y_w = quat_apply(
            asset.data.root_link_quat_w,
            asset.data.root_link_quat_w.new_tensor([0.0, 1.0, 0.0]).expand(
                env.num_envs, 3
            ),
        )
        lateral = torch.abs(torch.sum(delta_w * body_y_w, dim=-1))

        rescue = rescue_exemption(env)
        allow_target = rescue.unsqueeze(-1).float() * FEET_DISTANCE_SWING_MARGIN
        decay = FEET_DISTANCE_SWING_MARGIN * self.step_dt / FEET_DISTANCE_RELEASE_TIME_S
        self.allowance = torch.maximum(
            allow_target,
            torch.clamp(self.allowance - decay, min=0.0),
        )
        width_limit = (
            float(target_dist)
            + float(deadband)
            + self.allowance.amax(dim=-1)
        )
        excess = torch.clamp(lateral - width_limit, min=0.0)
        if hasattr(env, "extras"):
            env.extras["log"]["Metrics/feet_width_envelope_scale"] = (
                self.allowance.amax(dim=-1).mean() / FEET_DISTANCE_SWING_MARGIN
            )
        return excess * torch.where(recovery_state(env).active, 0.35, 1.0)


def last_action_controlled(
    env: ManagerBasedRlEnv, feedback_mode: str = "raw"
) -> torch.Tensor:
    """Read manager-owned history without advancing it for actor/critic calls."""
    action = env.action_manager.action.clone()
    if feedback_mode == "mean2":
        action = 0.5 * (action + env.action_manager.prev_action)
    elif feedback_mode != "raw":
        raise ValueError(f"Unknown action feedback contract: {feedback_mode!r}")
    action[:, ACTION_FEEDBACK_MASK] = 0.0
    return action


class normalized_motion_cost:
    """Pre-guard request changes, issued acceleration and joint speed budget."""

    minimum_recovery_s = _RecoveryState.minimum_recovery_s
    stable_confirmation_s = _RecoveryState.stable_confirmation_s
    maximum_recovery_s = _RecoveryState.maximum_recovery_s
    recovery_scale = _RecoveryState.recovery_scale

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        action_indices = tuple(
            cfg.params.get("action_indices", CONTROLLED_ACTION_INDICES)
        )
        self.env = env
        self.recovery = recovery_state(env)
        names = tuple(POLICY_JOINT_NAMES[index] for index in action_indices)
        asset = env.scene[cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
        self.joint_ids = tuple(asset.joint_names.index(name) for name in names)
        self.speed_limits = torch.tensor(
            [next(limit for token, limit in JOINT_SPEED_SOFT_LIMITS.items()
                  if token in name) for name in names],
            device=env.device,
        )
        # Separate actual shoulder-speed budget from request/acceleration references.
        self.request_speed_limits = self.speed_limits.clone()
        self.shoulder_speed_columns = tuple(i for i, name in enumerate(names) if "shoulder_pitch" in name)
        self.swing_ankle_columns = [
            names.index(f"{side}_leg_ankle_pitch_joint") for side in ("left", "right")
        ] if cfg.params.get("ankle_swing_target_speed") is not None else []
        self.swing_ankle_contact = env.scene["feet_ground_contact"] if self.swing_ankle_columns else None
        self.speed_weights = torch.zeros_like(self.speed_limits)
        for tokens, weight in JOINT_SPEED_GROUP_WEIGHTS:
            indices = [index for index, name in enumerate(names)
                       if any(token in name for token in tokens)]
            self.speed_weights[indices] = weight / len(indices)
        self.speed_history = torch.zeros(
            (env.num_envs, 3, len(names)), device=env.device
        )
        self.speed_samples = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        self.previous_target_speed = torch.zeros_like(self.speed_history[:, 0])
        self.target_history_valid = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self.previous_request_delta = torch.zeros_like(self.previous_target_speed)
        self.request_samples = torch.zeros_like(self.speed_samples)
        self.stand_blend = torch.zeros(env.num_envs, device=env.device)
        # 50 ms is a normalization scale, not a commanded transition duration.
        self.accel_reference = self.speed_limits / 0.05
        self.motion_scale = MOTION_INITIAL_SCALE
        self.quality_totals = torch.zeros(4, device=env.device)
        self.quality_iteration = 0
        self.quality_ema: tuple[float, float] | None = None
        self.ready_iterations = 0
        self.ramp_iterations = 0
        self.quality_ready = False
        self.quality_unlocked = False
        self.terminal_scale = bool(cfg.params.get("terminal_scale", False))

    def _update_motion_scale(
        self, env: ManagerBasedRlEnv, command_name: str, asset: Entity
    ) -> None:
        # Fixed-scale fine-tuning still records walking quality for diagnostics.
        iteration = int(getattr(env, "common_step_counter", 0)) // STEPS_PER_ITERATION
        if iteration != self.quality_iteration:
            totals = self.quality_totals.clone()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(totals)
            air_sum, air_count, progress_sum, progress_count = totals.tolist()
            if air_count > 0 and progress_count > 0:
                quality = (air_sum / air_count, progress_sum / progress_count)
                self.quality_ema = quality if self.quality_ema is None else tuple(
                    old + 0.02 * (new - old)
                    for old, new in zip(self.quality_ema, quality)
                )
                self.quality_ready = (
                    self.quality_ema[0] >= QUALITY_AIR_MIN
                    and self.quality_ema[1] >= QUALITY_PROGRESS_MIN
                )
            else:
                self.quality_ready = False
            self.ready_iterations = (
                self.ready_iterations + 1 if self.quality_ready else 0
            )
            self.quality_unlocked |= self.ready_iterations >= MOTION_READY_ITERATIONS
            if self.quality_unlocked and air_count > 0 and progress_count > 0:
                self.ramp_iterations = min(
                    self.ramp_iterations + 1, MOTION_RAMP_ITERATIONS
                )
            self.motion_scale = MOTION_INITIAL_SCALE + (1.0 - MOTION_INITIAL_SCALE) * (
                self.ramp_iterations / MOTION_RAMP_ITERATIONS
            )
            self.quality_totals.zero_()
            self.quality_iteration = iteration
        if _MOTION_FIXED_SCALE is not None:
            self.motion_scale = _MOTION_FIXED_SCALE
        elif self.terminal_scale or pinned_curriculum():
            self.motion_scale = 1.0
        try:
            sensor = env.scene["feet_ground_contact"]
        except KeyError:
            return
        command = env.command_manager.get_command(command_name)
        norm = torch.linalg.vector_norm(command[:, :2], dim=-1)
        normal_walk = (
            (norm >= QUALITY_MIN_WALK_SPEED)
            & (command[:, 2].abs() <= QUALITY_MAX_YAW_SPEED)
            & ~self.recovery_active
        )
        air = sensor.data.current_air_time
        airborne = (air > 0.0) & normal_walk[:, None]
        progress = (
            (asset.data.root_link_lin_vel_b[:, :2] * command[:, :2]).sum(dim=-1)
            / norm.square().clamp_min(1e-6)
        ).clamp(-1.0, 1.2)
        self.quality_totals += torch.stack((
            (air * airborne).sum(), airborne.sum(),
            (progress * normal_walk).sum(), normal_walk.sum(),
        ))

    @property
    def recovery_active(self) -> torch.Tensor:
        return self.recovery.active

    @property
    def recovery_elapsed(self) -> torch.Tensor:
        return self.recovery.elapsed

    @property
    def stable_elapsed(self) -> torch.Tensor:
        return self.recovery.stable_elapsed

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.recovery.reset(env_ids)
        self.speed_history[env_ids] = 0.0
        self.speed_samples[env_ids] = 0
        self.previous_target_speed[env_ids] = 0.0
        self.target_history_valid[env_ids] = False
        self.previous_request_delta[env_ids] = 0.0
        self.request_samples[env_ids] = 0
        self.stand_blend[env_ids] = 0.0
        directional_step_state(self.env).reset(env_ids)

    def mark_push(
        self,
        env_ids: torch.Tensor,
        direction_body_xy: torch.Tensor | None = None,
    ) -> None:
        # Preserve an in-progress swing. Clearing the shared tracker here would
        # hide the rescue step when a push lands mid-swing.
        directional_step_state(self.env).mark_push(env_ids, direction_body_xy)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        action_indices: tuple[int, ...] = CONTROLLED_ACTION_INDICES,
        command_name: str = "twist",
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        terminal_scale: bool = False,
        request_curvature_scale: float = 0.0,
        balanced_recovery: bool = False,
        ankle_swing_target_speed: float | None = None,
    ) -> torch.Tensor:
        action = env.action_manager.get_term("joint_pos")
        delta = action.target_delta[:, action_indices]
        request_delta = action.request_delta[:, action_indices]
        asset: Entity = env.scene[asset_cfg.name]
        self.recovery.update(env, command_name)
        self._update_motion_scale(env, command_name, asset)
        if balanced_recovery:
            blend = self.recovery.blend()
            smooth_scale = 1.0 - 0.30 * blend
            speed_scale = 1.0 - 0.75 * blend
        else:
            smooth_scale = torch.where(self.recovery_active, self.recovery_scale, 1.0)
            speed_scale = (~self.recovery_active).float()
        log = env.extras["log"]
        log["Metrics/action_smooth_scale"] = smooth_scale.mean()
        log["Metrics/action_delta_rms"] = delta.square().mean(dim=1).sqrt().mean()
        log["Metrics/recovery_active_frac"] = self.recovery_active.float().mean()
        # Square each sample's excess before averaging so brief bursts survive.
        self.speed_history = self.speed_history.roll(1, dims=1)
        joint_speed = asset.data.joint_vel[:, self.joint_ids].abs()
        excess = torch.relu(joint_speed / self.speed_limits - 1.0)
        normal = ~self.recovery_active
        cmd = env.command_manager.get_command(command_name)
        target_speed = delta / env.step_dt
        speed_cost = excess.square()
        if self.swing_ankle_contact is not None:
            assert ankle_swing_target_speed is not None
            air = self.swing_ankle_contact.data.current_air_time
            assert air is not None
            straight = (
                (cmd[:, :2].norm(dim=-1) >= QUALITY_MIN_WALK_SPEED)
                & (cmd[:, 2].abs() <= QUALITY_MAX_YAW_SPEED)
                & normal
            )
            columns = self.swing_ankle_columns
            active = straight[:, None] & (air > 0.0)
            budget = ankle_swing_target_speed
            reverse = (cmd[:, 0] <= -QUALITY_MIN_WALK_SPEED) & straight
            budget = budget - 0.5 * fresh_gait_progress(env) * reverse[:, None]
            target_excess = torch.relu(
                target_speed[:, columns].abs() - budget
            ) / self.speed_limits[columns]
            # Price the larger excess once. If the actuator cannot follow
            # a fast target, slower measured motion cannot hide the demand.
            measured = speed_cost[:, columns]
            combined = torch.maximum(measured, target_excess.square() * active)
            log["Metrics/swing_ankle_target_budget_increment"] = (combined - measured).mean()
            speed_cost[:, columns] = combined
            log["Metrics/swing_ankle_target_budget_active"] = active.float().mean()
        history_mask = torch.ones_like(normal) if balanced_recovery else normal
        self.speed_history[:, 0] = speed_cost * history_mask[:, None]
        self.speed_samples = (self.speed_samples + 1).clamp_max(3)
        log["Metrics/joint_speed_over_frac"] = (excess > 0.0).float().mean()
        log["Metrics/joint_speed_over_frac_normal"] = (
            ((excess > 0.0) * normal[:, None]).sum()
            / (normal.sum() * excess.shape[1]).clamp_min(1)
        )
        target_accel = (target_speed - self.previous_target_speed) / env.step_dt
        target_accel = target_accel * self.target_history_valid[:, None]
        self.previous_target_speed.copy_(target_speed)
        self.target_history_valid.fill_(True)
        rate_cost = (
            request_delta / env.step_dt / self.request_speed_limits
        ).square().mean(dim=-1)
        accel = (target_accel / self.accel_reference).abs()
        accel_cost = torch.where(
            accel <= 1.0, 0.5 * accel.square(), accel - 0.5
        ).mean(dim=-1)
        speed_budget_cost = (
            self.speed_history.sum(dim=1) / self.speed_samples[:, None]
            * self.speed_weights
        ).sum(dim=-1)
        # Use pre-guard requests so slew saturation cannot hide rapid reversal.
        # Moving regularization follows the original v328 quality course.
        # Requests are measured before slew clipping; issuing the same clipped
        # target must not hide alternating large requests. Ignore reset startup.
        curvature = (
            (request_delta - self.previous_request_delta)
            / (self.request_speed_limits * env.step_dt)
        ).square().mean(dim=-1) * (self.request_samples >= 2)
        self.previous_request_delta.copy_(request_delta)
        self.request_samples = (self.request_samples + 1).clamp_max(2)
        standing = (cmd.abs().sum(-1) == 0.0).float()
        # Fade into quiet standing, release immediately on a walking command.
        self.stand_blend = torch.where(
            standing.bool(), (self.stand_blend + env.step_dt / 0.30).clamp_max(1.0), 0.0
        )
        # Curvature applies only to an exact zero command, with the
        # existing 0.30 s settling blend; any moving command releases it.
        curvature_weight = request_curvature_scale * STANDING_REQUEST_CURVATURE_COST * self.stand_blend
        cost = (
            smooth_scale * REQUEST_SPEED_COST * rate_cost
            + smooth_scale * curvature_weight * curvature
            + self.motion_scale * (
                smooth_scale * TARGET_ACCEL_COST * accel_cost
                + ACTUAL_SPEED_COST * speed_budget_cost * speed_scale
            )
        )
        log["Metrics/motion_cost_scale"] = delta.new_tensor(self.motion_scale)
        log["Metrics/recovery_speed_cost_scale"] = speed_scale.mean()
        log["Metrics/motion_quality_ready"] = delta.new_tensor(float(self.quality_ready))
        if self.quality_ema is not None:
            log["Metrics/quality_air_ema"] = delta.new_tensor(self.quality_ema[0])
            log["Metrics/quality_progress_ema"] = delta.new_tensor(self.quality_ema[1])
        log["Metrics/request_speed_cost"] = rate_cost.mean()
        log["Metrics/target_acceleration_cost"] = accel_cost.mean()
        log["Metrics/joint_speed_budget_cost"] = speed_budget_cost.mean()
        log["Metrics/request_curvature_cost"] = curvature.mean()
        log["Metrics/request_curvature_weight"] = curvature_weight.mean()
        for label, mask in (("normal", ~self.recovery_active), ("recovery", self.recovery_active)):
            log[f"Metrics/motion_cost_{label}"] = (
                (cost * mask).sum() / mask.sum().clamp_min(1)
            )
        return cost


def push_by_setting_velocity_with_recovery(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Apply the official velocity kick and latch only nonzero sampled pushes."""
    asset: Entity = env.scene[asset_cfg.name]
    velocity = asset.data.root_link_vel_w[env_ids]
    ranges = velocity.new_tensor([
        velocity_range.get(key, (0.0, 0.0))
        for key in ("x", "y", "z", "roll", "pitch", "yaw")
    ])
    kick = sample_uniform(ranges[:, 0], ranges[:, 1], velocity.shape, device=env.device)
    asset.write_root_link_velocity_to_sim(velocity + kick, env_ids=env_ids)
    # Root velocity caches are refreshed later, so inspect the sampled kick,
    # not the stale post-write cvel used by root_link_vel_w.
    pushed_mask = kick.abs().amax(dim=1) > 1e-6
    pushed_ids = env_ids[pushed_mask]
    term = env.reward_manager.get_term_cfg("target_angle_smoothness").func
    direction_body_xy = None
    if len(pushed_ids) > 0:
        direction_body_xy = quat_apply_inverse(
            asset.data.root_link_quat_w[pushed_ids],
            kick[pushed_mask, :3],
        )[:, :2]
    term.mark_push(pushed_ids, direction_body_xy)


def _sole_offsets_torch(
    site_quat_w: torch.Tensor,
    support_points: tuple[tuple[tuple[float, float, float], ...], ...],
) -> torch.Tensor:
    points = site_quat_w.new_tensor(support_points)
    num_feet, num_points = points.shape[:2]
    local_points = points.unsqueeze(0).expand(site_quat_w.shape[0], -1, -1, -1)
    quats = site_quat_w[:, :num_feet, None, :].expand(
        -1, -1, num_points, -1
    )
    return quat_apply(quats, local_points)


def sole_clearance_torch(
    site_pos_w: torch.Tensor,
    site_quat_w: torch.Tensor,
    support_points: tuple[tuple[tuple[float, float, float], ...], ...],
) -> torch.Tensor:
    """Return the lowest calibrated sole-point height for each selected foot."""
    offsets = _sole_offsets_torch(site_quat_w, support_points)
    num_feet = offsets.shape[1]
    return (site_pos_w[:, :num_feet, None, :] + offsets)[..., 2].amin(dim=-1)


def feet_air_time(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold_min: float = 0.05,
    threshold_max: float = 0.5,
    command_name: str | None = None,
    command_threshold: float = 0.5,
    include_turn: bool = False,
) -> torch.Tensor:
    """Official air-time window with an optional turning command gate."""
    reward = _official_feet_air_time(
        env,
        sensor_name=sensor_name,
        threshold_min=float(threshold_min),
        threshold_max=float(threshold_max),
        command_name=None,
    )
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear = torch.linalg.vector_norm(command[:, :2], dim=1)
            moving = linear + command[:, 2].abs() if include_turn else linear
            active = moving > float(command_threshold)
            reward = reward * active.float()
            if include_turn and curriculum_iters(env) >= TURN_CREDIT_RAMP[0]:
                landing = env.reward_manager.get_term_cfg("landing_peak_height_error").func
                air_time = env.scene[sensor_name].data.current_air_time
                in_range = (air_time > threshold_min) & (air_time < threshold_max)
                if E_WALK:
                    # For translation, price only the in-window air credit that is
                    # actually earned. A tall foot gets the original budget.
                    speed = command[:, 0].abs()
                    height = rhoban_sole_target(speed)
                    peak_ratio = (landing.sample_peak(env) / height[:, None]).clamp(0., 1.)
                    walking = ((speed - .05) / .05).clamp(0., 1.) * (command[:, 2].abs() <= .05)
                    walking *= ~rescue_exemption(env)
                    ramp = course_ramp(curriculum_iters(env), 3500, 6000)
                    discount = E_AIR_HEIGHT_SHARE * ramp * walking * ((1. - peak_ratio) * in_range).sum(-1)
                    reward -= discount
                    env.extras["log"]["Metrics/air_credit_height_discount"] = discount.mean()
                reward -= landing.reserve_turn_air_credit(env, command, linear, active, in_range)
    return reward


def feet_clearance(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    target_height: float,
    minimum_swing_time: float,
    command_name: str | None = None,
    command_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    support_points: tuple[
        tuple[tuple[float, float, float], ...], ...
    ] = (),
) -> torch.Tensor:
    """Charge the remaining peak clearance deficit during a translational swing."""
    contact_sensor = env.scene[sensor_name]
    current_air_time = contact_sensor.data.current_air_time
    assert current_air_time is not None
    term = env.reward_manager.get_term_cfg("landing_peak_height_error").func
    peak_height = term.sample_peak(env)
    valid_swing = current_air_time >= float(minimum_swing_time)
    deficit = torch.relu(float(target_height) - peak_height) / float(target_height)
    peak_cost = deficit.square() * valid_swing
    cost = peak_cost.sum(dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            moving = torch.linalg.vector_norm(command[:, :2], dim=1)
            cost = cost * (moving > float(command_threshold)).float()
    return cost


def rhoban_sole_target(speed):
    low, high = RHOBAN_SOLE_TARGETS_M
    return low + (high - low) * ((speed - .10) / .10).clamp(0., 1.)


def rhoban_sole_clearance(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_sensor_name: str,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
    sensor_name: str,
) -> torch.Tensor:
    """Blend a lowest-sole peak deficit into the Rhoban cost during translation."""
    ramp = course_ramp(curriculum_iters(env), *RHOBAN_CLEARANCE_RAMP)
    if ramp == 0.:
        return _official_feet_clearance(
            env, target_height, height_sensor_name, command_name, command_threshold, asset_cfg,
        )

    command = env.command_manager.get_command(command_name)
    speed = command[:, 0].abs()
    translation = ((speed - .05) / .05).clamp(0., 1.)
    straight = ((.15 - command[:, 2].abs()) / .10).clamp(0., 1.)
    walking = translation * straight * ~rescue_exemption(env)
    air_time = env.scene[sensor_name].data.current_air_time
    blend_start, blend_end = RHOBAN_SOLE_BLEND_AGE_S
    phase = ((air_time - blend_start) / (blend_end - blend_start)).clamp(0., 1.)
    phase = phase.square() * (3. - 2. * phase)

    desired = rhoban_sole_target(speed).unsqueeze(-1)
    landing = env.reward_manager.get_term_cfg("landing_peak_height_error").func
    peak = landing.sample_peak(env)
    deficit = (1. - peak / desired).clamp(0., 1.)
    sole_cost = RHOBAN_SOLE_DEFICIT_SCALE * deficit.square()

    # Replace the original contribution of each eligible foot, retaining the
    # stance-foot contribution and the original pure-turn and recovery behavior.
    asset = env.scene[asset_cfg.name]
    foot_velocity = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2].norm(dim=-1)
    foot_height = env.scene[height_sensor_name].data.heights
    original_foot = (foot_height - target_height).abs() * foot_velocity
    blend = ramp * walking[:, None] * phase
    active = command[:, :2].norm(dim=-1) + command[:, 2].abs() > command_threshold
    adjusted = torch.lerp(original_foot, sole_cost, blend).sum(-1) * active
    env.extras["log"]["Metrics/sole_clearance_deficit"] = (
        (deficit * blend).sum() / blend.sum().clamp_min(1.)
    )
    return adjusted


def descent_xy_rate(height, peak, vx, vy, vz, command_vx, command_wz, reverse_y_extra=0., reverse_x_extra=0.):
    """Per-second cost at the lowest sole point. All velocities are ground-relative."""
    descent = ((peak - height) / peak.clamp_min(.006)).clamp(0., 1.)
    # Early swing retains placement authority. Low shuffles have no singularity.
    blend = descent.square()
    fast = ((command_vx.abs() - .10) / .10).clamp(0., 1.)
    turn = (command_wz.abs() / .35).clamp(0., 1.)
    end_x = torch.where(command_vx < 0., .46 + .09 * fast, .30 + .23 * fast)
    end_x = end_x - reverse_x_extra * (command_vx < 0.)
    start_x = .68 + .40 * fast
    free_x = torch.lerp(start_x, end_x, blend) + .05 * turn
    free_y = .16 - .10 * blend + .08 * turn
    free_y -= reverse_y_extra * blend * (command_vx < -.05) * (command_wz.abs() <= .05)
    x = ((vx.abs() - free_x) / .18).clamp_min(0.)
    y = ((vy.abs() - free_y) / .09).clamp_min(0.)
    def huber(t):
        return torch.where(t < 1., t.square(), 2. * t - 1.)
    rate = .08 * (huber(x) + huber(y)).clamp_max(2.)
    return rate * ((peak - height > .0005) & (vz < 0.))


def stop_touchdown_sequence(previous, stopping, contact, air_time, peak):
    """Credit no extra steps. Count only consecutive, distinct full swings in a stop."""
    valid = contact & (air_time >= .060) & (peak >= .003)
    foot = valid[:, 0].float() - valid[:, 1].float()
    previous = previous * (stopping & (contact.sum(-1) <= 1))
    event = stopping & (contact.sum(-1) == 1) & (foot != 0.)
    return torch.where(event, foot, previous), event & (foot == previous), event


class SupportTransfer(placement.LoadedLanding):
    """Per-foot history for gated turn credit and post-settlement reverse lifts."""

    def __init__(self, feet):
        super().__init__(feet)
        self.direction = torch.zeros_like(feet[:, 0])
        self.last_loaded = torch.zeros_like(self.direction)
        self.confirmed_foot = torch.zeros_like(self.direction)
        self.double_support = torch.zeros_like(self.direction)
        self.new_lift = torch.zeros_like(feet, dtype=torch.bool)

    def turn(self, direction, slow, air, landed, load, credit, dt):
        continuing = slow & (direction == self.direction)
        self.last_loaded *= continuing
        confirmed = self.confirm(slow, continuing, air, landed, load, credit, dt)
        foot = confirmed[:, 0].float() - confirmed[:, 1].float()
        self.confirmed_foot.copy_(foot)
        paid = (self.credit * confirmed).sum(-1) * ((foot != 0) & (foot != self.last_loaded))
        self.last_loaded = torch.where(foot != 0, foot, self.last_loaded)
        self.credit.masked_fill_(confirmed, 0.)
        self.direction.copy_(direction)
        return paid

    def reverse_lift(self, active, quiet, air_time, peak, previous_foot, load, dt):
        # Remember which foot lifted *after* the base settled. Never classify
        # a swing already in flight at release as a new step.
        repeat = torch.stack((previous_foot == 1., previous_foot == -1.), dim=-1)
        new = ((self.double_support >= .04 - 1e-6) & quiet)[:, None] & repeat
        self.new_lift = (self.new_lift | new) & (air_time > 0.) & active[:, None]
        valid = self.new_lift & (air_time >= .060 - 1e-6) & (peak >= .003)
        self.new_lift &= ~valid
        stable = active & quiet & (load >= .15).all(-1) & (air_time <= 0.).all(-1)
        self.double_support = torch.where(stable, self.double_support + dt, 0.)
        return valid.any(-1)


class feet_swing_height:
    """Score peak clearance at landing and pre-contact descent speed during motion or recovery."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        site_ids = cfg.params["asset_cfg"].site_ids
        num_feet = asset.num_sites if isinstance(site_ids, slice) else len(site_ids)
        self.peak_heights = torch.zeros(
            (env.num_envs, num_feet), device=env.device, dtype=torch.float32
        )
        self.device = env.device
        self.step_dt = env.step_dt
        self.asset_cfg = cfg.params["asset_cfg"]
        self.sensor_name = cfg.params["sensor_name"]
        self.command_name = cfg.params["command_name"]
        self.support_points = cfg.params["support_points"]
        self.height_raw_scale = LANDING_HEIGHT_COST / abs(cfg.weight)
        self.impact_raw_scale = LANDING_IMPACT_COST / abs(cfg.weight)
        self.recovery = recovery_state(env)
        self.official_peak = OfficialSwingHeight(cfg, env) if RHOBAN_FOOT_REWARDS else None
        if self.official_peak is None:
            self.descent_peak = torch.zeros_like(self.peak_heights)
            self.descent_vx = torch.zeros_like(self.peak_heights)
            self.descent_wz = torch.zeros_like(self.peak_heights)
            self.interrupted = torch.zeros_like(self.peak_heights, dtype=torch.bool)
            self.descent_cost = torch.zeros(env.num_envs, device=env.device)
            self.descent_landing_count = torch.zeros_like(self.descent_cost)
        if LANDING_STOP:
            self.last_stop_foot = torch.zeros(env.num_envs, device=env.device)
        if LOAD_TURN or HIP_GAIT:
            self.transfer = SupportTransfer(self.peak_heights)
        if FLAT_COURSE:
            self.placement = placement.ForwardPlacement(self.peak_heights)
        if TURN_PROGRESS:
            self.last_turn_pair_step = torch.full((env.num_envs,), -100000, dtype=torch.long, device=env.device)
        self.last_down_speed = torch.zeros_like(self.peak_heights)
        if HIP_GAIT:
            self.landing_pitch = torch.zeros_like(self.peak_heights)
            self.pitch_frames = torch.zeros_like(self.peak_heights, dtype=torch.long)
            if HIP_ARM_GROUP == "hip_gait_ankle":
                robot = env.scene[self.asset_cfg.name]
                self.ankle_ids = [robot.joint_names.index(f"{side}_leg_ankle_pitch_joint")
                                  for side in ("left", "right")]
        self.air_sample_valid = torch.zeros_like(self.peak_heights, dtype=torch.bool)
        self.impact_cost = torch.zeros(env.num_envs, device=env.device)
        self.landing_count = torch.zeros_like(self.impact_cost)
        self.landing_down_sum = torch.zeros_like(self.impact_cost)
        self.support_duration = torch.zeros_like(self.peak_heights)
        self.support_direction = torch.zeros_like(self.impact_cost)
        self.support_cost_scale = 0.25 / abs(cfg.weight)
        self.turn_air_to_landing_scale = AIR_TIME_WEIGHT / abs(cfg.weight)
        self.turn_streak_to_landing_scale = 1.0 / abs(cfg.weight)
        self.turn_direction = torch.zeros_like(self.impact_cost)
        self.last_turn_foot = torch.zeros_like(self.impact_cost)
        self.turn_air_credit = torch.zeros_like(self.peak_heights)
        self.turn_streak = torch.zeros_like(self.impact_cost)
        self.slow_turn = torch.zeros_like(self.impact_cost, dtype=torch.bool)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.peak_heights[env_ids] = 0.0
        if self.official_peak is None:
            self.descent_peak[env_ids] = 0.
            self.interrupted[env_ids] = False
            self.descent_cost[env_ids] = 0
            self.descent_landing_count[env_ids] = 0
        else:
            self.official_peak.peak_heights[env_ids] = 0.
        if LANDING_STOP:
            self.last_stop_foot[env_ids] = 0.
        if LOAD_TURN or HIP_GAIT:
            self.transfer.reset(env_ids)
        if FLAT_COURSE:
            self.placement.reset(env_ids)
        if TURN_PROGRESS:
            self.last_turn_pair_step[env_ids] = -100000
        self.last_down_speed[env_ids] = 0.0
        if HIP_GAIT:
            self.pitch_frames[env_ids] = 0
        self.air_sample_valid[env_ids] = False
        self.impact_cost[env_ids] = 0.0
        self.landing_count[env_ids] = 0.0
        self.landing_down_sum[env_ids] = 0.0
        self.support_duration[env_ids] = 0.0
        self.support_direction[env_ids] = 0.0
        self.turn_direction[env_ids] = 0.0
        self.last_turn_foot[env_ids] = 0.0
        self.turn_air_credit[env_ids] = 0.0
        self.turn_streak[env_ids] = 0.0
        self.slow_turn[env_ids] = False

    def reserve_turn_air_credit(self, env, command, moving, active, in_range):
        direction = torch.sign(command[:, 2])
        self.recovery.update(env, self.command_name)
        turning = active & (moving <= 0.01) & (command[:, 2].abs() >= 0.10)
        turning &= ~rescue_exemption(env)
        continuing = turning & (direction == self.turn_direction)
        slow = turning & (command[:, 2].abs() <= SLOW_TURN_MAX_YAW_RAD_S)
        if TURN_PROGRESS:
            self.last_turn_pair_step.masked_fill_(~(continuing & slow), -100000)
        self.turn_streak *= continuing & slow & self.slow_turn
        self.slow_turn.copy_(slow)
        self.last_turn_foot *= continuing
        self.turn_air_credit *= continuing[:, None]
        self.turn_direction.copy_(torch.where(turning, direction, 0.0))
        blend = course_ramp(curriculum_iters(env), *TURN_CREDIT_RAMP)
        reserved = in_range * slow[:, None] * (TURN_ALTERNATION_AIR_REWARD_FRACTION * blend)
        self.turn_air_credit += reserved * env.step_dt
        return reserved.sum(-1)

    def _settle_turn_air_credit(self, env, contact, air_time, current_air_time):
        valid = contact & (self.peak_heights >= 0.005) & (air_time >= AIR_TIME_THRESHOLD_MIN)
        valid &= ((self.turn_direction != 0) & (contact.sum(-1) == 1))[:, None]
        foot = valid[:, 0].float() - valid[:, 1].float()
        if LOAD_TURN or HIP_GAIT:
            load = foot_load_fraction(env.scene[self.sensor_name], env.scene[self.asset_cfg.name])
            transfer_paid = self.transfer.turn(
                self.turn_direction, self.slow_turn, current_air_time > 0, valid,
                load, self.turn_air_credit, env.step_dt)
            if FRESH_SUPPORT or HIP_GAIT:
                foot = self.transfer.confirmed_foot
        pair = (foot != 0) & (self.last_turn_foot != 0)
        repeated = pair & (foot == self.last_turn_foot)
        if TURN_PROGRESS:
            self.last_turn_pair_step.masked_fill_(pair & ~repeated & self.slow_turn, env.common_step_counter)
        if FRESH_SUPPORT or HIP_GAIT:
            # The reserved budget already ramps from fresh updates 3500 to 7000.
            paid = transfer_paid
        else:
            paid = (self.turn_air_credit * valid).sum(-1) * ((foot != 0) & ~repeated)
            if SUPPORT_REFINEMENT:
                stage = curriculum_iters(env) - (SUPPORT_PARENT + 1)
                paid = torch.lerp(paid, transfer_paid, course_ramp(stage, 0, 500))
        count = torch.where(repeated, self.turn_streak + 1.0, 1.0)
        self.turn_streak.copy_(torch.where(self.slow_turn & (foot != 0), count, self.turn_streak))
        long_streak = repeated & self.slow_turn & (self.turn_streak >= 3)
        streak_cost = (
            TURN_STREAK_COST_INITIAL + (self.turn_streak - 3.0) * TURN_STREAK_COST_INCREMENT
        ).clamp(0.0, TURN_STREAK_COST_MAX) * long_streak
        ramp = course_ramp(curriculum_iters(env), *TURN_CREDIT_RAMP)
        self.last_turn_foot.copy_(torch.where(foot != 0, foot, self.last_turn_foot))
        self.turn_air_credit.masked_fill_(contact | (current_air_time <= 0), 0.0)
        env.extras["log"]["Metrics/turn_same_foot_repeat_fraction"] = (
            repeated.sum() / pair.sum().clamp_min(1)
        )
        env.extras["log"]["Metrics/turn_alternation_paid"] = paid.mean()
        env.extras["log"]["Metrics/turn_long_same_foot_fraction"] = (
            long_streak.sum() / (self.slow_turn & pair).sum().clamp_min(1)
        )
        return (self.turn_air_to_landing_scale * paid
                - self.turn_streak_to_landing_scale * ramp * streak_cost) / env.step_dt

    def sample_peak(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        """Share the current swing peak; touchdown settlement owns its reset."""
        asset = env.scene[self.asset_cfg.name]
        ids = self.asset_cfg.site_ids
        heights = sole_clearance_torch(
            asset.data.site_pos_w[:, ids], asset.data.site_quat_w[:, ids],
            self.support_points,
        )
        in_air = env.scene[self.sensor_name].data.current_air_time > 0.0
        # max is idempotent when both height terms sample the same policy frame.
        self.peak_heights = torch.where(
            in_air, torch.maximum(self.peak_heights, heights), self.peak_heights,
        )
        return self.peak_heights

    def sample_substep(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        asset = env.scene[self.asset_cfg.name]
        ids = self.asset_cfg.site_ids
        offsets = _sole_offsets_torch(
            asset.data.site_quat_w[:, ids], self.support_points
        )
        heights = asset.data.site_pos_w[:, ids, None, 2] + offsets[..., 2]
        lowest = heights.argmin(dim=-1)
        offset = offsets.gather(
            2, lowest[..., None, None].expand(-1, -1, 1, 3)
        ).squeeze(2)
        omega = asset.data.site_ang_vel_w[:, ids]
        vertical_speed = (
            asset.data.site_lin_vel_w[:, ids, 2]
            + omega[..., 0] * offset[..., 1] - omega[..., 1] * offset[..., 0]
        )
        down_speed = torch.relu(-vertical_speed)
        sensor = env.scene[self.sensor_name]
        in_air = sensor.data.current_air_time > 0.0
        command = env.command_manager.get_command(self.command_name)
        moving = (
            (torch.linalg.vector_norm(command[:, :2], dim=-1) > 0.01)
            | (command[:, 2].abs() > 0.01)
        )
        # Contacts, poses and cvel share the same pre-integration physics state.
        # Latch the last airborne sample, not velocity already reduced by contact.
        landing = (
            sensor.compute_first_contact(dt=env.physics_dt)
            & self.air_sample_valid
            & (sensor.data.last_air_time >= MIN_DIRECTIONAL_STEP_AIR_S)
            & (moving | self.recovery.active)[:, None]
        )
        scale = torch.where(self.recovery.active, self.recovery.recovery_scale, 1.0)
        excess = torch.relu(
            (self.last_down_speed - LANDING_DOWN_SPEED_FREE)
            / LANDING_DOWN_SPEED_SCALE
        )
        forward = (command[:, 0] >= QUALITY_MIN_WALK_SPEED)
        forward &= (command[:, 2].abs() <= QUALITY_MAX_YAW_SPEED) & ~self.recovery.active
        scale = scale * (1.0 + 0.5 * fresh_gait_progress(env) * forward)
        shape = course_ramp(curriculum_iters(env), FOUNDATION_UPDATES, REFINEMENT_RAMP_END) if LANDING_STOP else 0.
        if HIP_GAIT and shape:
            straight = (command[:, 1:] == 0.).all(-1) & ~rescue_exemption(env)
            straight &= env.command_manager.get_term(self.command_name).stop_remaining <= 0.
            rear = straight * ((-command[:, 0] - .12) / .08).clamp(0., 1.)
            scale = scale * (1. + .30 * shape * rear)
            pitch = euler_xyz_from_quat(asset.data.root_link_quat_w)[1][:, None]
            fwd = straight * ((command[:, 0] - .10) / .10).clamp(0., 1.)
            self.landing_pitch.copy_(torch.where(landing, pitch, self.landing_pitch))
            self.pitch_frames.copy_(torch.where(landing, round(.06/env.physics_dt),
                                                 (self.pitch_frames - 1).clamp_min(0)))
            self.pitch_frames.masked_fill_(in_air | (fwd[:, None] <= 0.), 0)
            loaded = (self.pitch_frames > 0) & (foot_load_fraction(sensor, asset) >= .20)
            angle = pitch - self.landing_pitch
            pitch_delta = torch.atan2(angle.sin(), angle.cos()).abs()
            excess_pitch = ((pitch_delta - math.radians(.6)) / math.radians(.6)).clamp(0., 2.)
            self.descent_cost += .10 * env.physics_dt * shape * fwd * (loaded * excess_pitch.square()).sum(-1)
        share = DESCENT_Z_SHARE * shape
        terminal = excess.square() * landing
        if share:
            same_cmd = (command[:, 0:1] == self.descent_vx) & (command[:, 2:3] == self.descent_wz)
            priced = (self.descent_vx.abs() > .05) | (self.descent_wz.abs() >= .10)
            # A barely lifted foot gets the original impact cost even when it has
            # no useful descent history to supply the replacement signal.
            lift_fraction = (self.descent_peak / .005).clamp(0., 1.)
            terminal *= 1. - share * lift_fraction * (priced & same_cmd & ~self.interrupted & ~rescue_exemption(env)[:, None])
        self.impact_cost += terminal.sum(dim=-1) * scale
        self.landing_count += landing.sum(dim=-1)
        self.landing_down_sum += (self.last_down_speed * landing).sum(dim=-1)
        ramp = course_ramp(curriculum_iters(env), FOUNDATION_UPDATES, DESCENT_XY_RAMP_END)
        if self.official_peak is None and ramp > 0.:
            lifted = in_air & ~self.air_sample_valid
            vx, wz = command[:, 0:1], command[:, 2:3]
            self.descent_vx = torch.where(lifted, vx, self.descent_vx)
            self.descent_wz = torch.where(lifted, wz, self.descent_wz)
            changed = (vx - self.descent_vx).abs() + (wz - self.descent_wz).abs() > 1e-5
            self.interrupted = (self.interrupted & ~lifted) | changed | rescue_exemption(env)[:, None]
            height = heights.amin(-1)
            self.descent_peak = torch.where(in_air, torch.maximum(self.descent_peak, height), 0.)
            point_v = asset.data.site_lin_vel_w[:, ids] + torch.cross(omega, offset, dim=-1)
            _, _, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
            c, s = yaw[:, None].cos(), yaw[:, None].sin()
            local_x = c * point_v[..., 0] + s * point_v[..., 1]
            local_y = -s * point_v[..., 0] + c * point_v[..., 1]
            enabled = (vx.abs() > .05) | (wz.abs() >= .10)
            reverse_y_extra = (.02 * ae_ramp(env, AE_SECONDARY_START, AE_SECONDARY_START + 250)
                               if getattr(env, "ae_secondary_enabled", False) else 0.)
            reverse_x_extra = .10 * shape if GAIT_RECIPE == "landing_stop_reverse_x" else 0.
            rear_gain = turn_refinement_gain(env, "rear")
            if rear_gain > 0.:
                straight = (self.descent_wz == 0.) & (command[:, 1:2] == 0.)
                slow = (1. - (self.descent_vx + .10).abs() / .05).clamp(0., 1.)
                fast = ((-self.descent_vx - .15) / .05).clamp(0., 1.)
                reverse_x_extra += .16 * rear_gain * straight * slow
                reverse_y_extra += .012 * rear_gain * straight * fast
            rate = descent_xy_rate(height, self.descent_peak, local_x, local_y, vertical_speed,
                                   self.descent_vx, self.descent_wz, reverse_y_extra, reverse_x_extra)
            eligible = in_air & enabled & ~self.interrupted
            self.descent_cost += env.physics_dt * (ramp * rate * eligible).sum(-1)
            if share:
                # Match the integrated budget to the terminal sample on the paired A/C replays.
                phase = ((self.descent_peak-height) / self.descent_peak.clamp_min(.006)).clamp(0., 1.)
                phase *= (self.descent_peak - height > .0005) & (vertical_speed < 0.)
                if HIP_ARM_GROUP == "hip_gait_ankle":
                    ankle_speed = asset.data.joint_vel[:, self.ankle_ids].abs()
                    excess_ankle = ((ankle_speed - 3.8) / 1.2).clamp(0., 2.)
                    ankle_cost = (phase * eligible * excess_ankle.square()).sum(-1)
                    self.descent_cost += .12 * env.physics_dt * shape * rear * ankle_cost
                seconds = .014 + .042 * (1. - (vx.abs() / .20).clamp(max=1.)).square()
                down_excess = ((down_speed - LANDING_DOWN_SPEED_FREE) / LANDING_DOWN_SPEED_SCALE).clamp_min(0.)
                dense = (down_excess * phase).square() * eligible * (self.descent_peak / .005).clamp(0., 1.)
                self.impact_cost += share * env.physics_dt * (dense / seconds).sum(-1) * scale
            self.descent_landing_count += (landing & enabled & ~self.interrupted).sum(-1)
        self.last_down_speed = torch.where(in_air, down_speed, 0.0)
        self.air_sample_valid.copy_(in_air)
        return (down_speed * in_air).mean(dim=-1)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        target_height: float,
        minimum_swing_time: float,
        command_name: str,
        command_threshold: float,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        support_points: tuple[
            tuple[tuple[float, float, float], ...], ...
        ] = (),
        height_sensor_name: str = "",
    ) -> torch.Tensor:
        contact_sensor = env.scene[sensor_name]
        command = env.command_manager.get_command(command_name)
        assert command is not None
        current_air_time = contact_sensor.data.current_air_time
        last_air_time = contact_sensor.data.last_air_time
        assert current_air_time is not None and last_air_time is not None
        self.sample_peak(env)
        first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
        moving = torch.linalg.vector_norm(command[:, :2], dim=1)
        active = (moving > float(command_threshold)).unsqueeze(-1)
        valid_landing = (
            first_contact & (last_air_time >= float(minimum_swing_time)) & active
        )
        if self.official_peak is None:
            error = self.peak_heights / float(target_height) - 1.0
            # Normalize the event costs and the integrated descent cost for RewardManager's dt.
            scale = torch.where(self.recovery.active, 0.35, 1.0)
            cost = self.height_raw_scale * torch.sum(
                error.square() * valid_landing.float(), dim=1
            ) * scale / env.step_dt
            cost += self.impact_raw_scale * self.impact_cost / env.step_dt
            cost += self.descent_cost / (abs(FOOT_SWING_HEIGHT_WEIGHT) * env.step_dt)
            env.extras["log"]["Metrics/descent_xy_cost_per_event"] = (
                self.descent_cost.sum() / self.descent_landing_count.sum().clamp_min(1)
            )
            self.descent_cost.zero_()
            self.descent_landing_count.zero_()
        else:
            cost = self.official_peak(env, sensor_name, height_sensor_name, .020, command_name, .01)
        if curriculum_iters(env) >= TURN_CREDIT_RAMP[0]:
            yaw = command[:, 2]
            turning = (moving <= 0.01) & (yaw.abs() >= 0.10) & (yaw.abs() <= SLOW_TURN_MAX_YAW_RAD_S)
            turning &= ~rescue_exemption(env)
            direction = torch.where(turning, yaw.sign(), 0.0)
            continuing = turning & (direction == self.support_direction)
            unloaded = (current_air_time >= .06) | (first_contact & (last_air_time >= .06))
            unloaded &= self.peak_heights >= 0.005
            self.support_duration = torch.where(
                continuing[:, None] & ~unloaded, self.support_duration + env.step_dt, 0.0
            )
            self.support_direction.copy_(direction)
            overdue = ((self.support_duration - TURN_SUPPORT_GRACE_S) / TURN_SUPPORT_RAMP_S).clamp(0.0, 1.0)
            support_blend = course_ramp(curriculum_iters(env), *TURN_CREDIT_RAMP)
            cost += self.support_cost_scale * support_blend * overdue.sum(-1)
            env.extras["log"]["Metrics/slow_turn_overdue_foot_fraction"] = (
                (overdue > 0).float().sum() / (2 * turning.sum()).clamp_min(1)
            )
            cost -= self._settle_turn_air_credit(env, first_contact, last_air_time, current_air_time)
            if LANDING_STOP:
                stopping = env.command_manager.get_term(command_name).stop_remaining > 0.
                stopping &= ~rescue_exemption(env)
                next_foot, repeated, event = stop_touchdown_sequence(
                    self.last_stop_foot, stopping, first_contact, last_air_time, self.peak_heights)
                repeat_cost = repeated.float()
                if LOAD_TURN:
                    term = env.command_manager.get_term(command_name)
                    reverse = stopping & term.reverse_stop
                    robot = env.scene[self.asset_cfg.name]
                    body = robot.data
                    quiet = (body.root_link_lin_vel_b[:, :2].norm(dim=-1) <= .06)
                    quiet &= body.root_link_ang_vel_b.norm(dim=-1) <= .60
                    quiet &= body.root_link_quat_w[:, 1:3].square().sum(-1) <= math.sin(math.radians(5.)) ** 2
                    renewed = self.transfer.reverse_lift(
                        reverse & (command == 0).all(-1), quiet, current_air_time,
                        self.peak_heights, self.last_stop_foot,
                        foot_load_fraction(contact_sensor, robot), env.step_dt)
                    stage = curriculum_iters(env) - (0 if FRESH_SUPPORT else SUPPORT_PARENT + 1)
                    start = getattr(env, "reverse_settle_start", None)
                    blend = (course_ramp(stage, start, start + 500) if start is not None else 0.) * reverse
                    repeat_cost = torch.lerp(repeat_cost, 2. * renewed.float(), blend)
                self.last_stop_foot.copy_(next_foot)
                cost += repeat_cost * (STOP_REPEAT_COST * support_blend / (abs(FOOT_SWING_HEIGHT_WEIGHT) * env.step_dt))
                env.extras["log"]["Metrics/stop_repeat_events"] = repeated.float().sum()
                env.extras["log"]["Metrics/stop_valid_events"] = event.float().sum()
        if FLAT_COURSE:
            robot = env.scene[asset_cfg.name]
            twist = env.command_manager.get_term(command_name)
            yaw = euler_xyz_from_quat(robot.data.root_link_quat_w)[2]
            observed = self.placement.update(
                command, twist.requested_velocity, (twist.stop_remaining <= 0.) & ~rescue_exemption(env),
                current_air_time > 0., first_contact & (last_air_time >= .125) & (self.peak_heights >= .005),
                robot.data.site_pos_w[:, asset_cfg.site_ids, :2], yaw, foot_load_fraction(contact_sensor, robot),
                robot.data.root_link_lin_vel_b[:, 0], env.step_dt, env.extras["log"],
            )
            start, end = FLAT_PLACEMENT_RAMP
            ramp = course_ramp(curriculum_iters(env), start, end)
            charge = .025 * ramp * observed
            cost += charge / (abs(FOOT_SWING_HEIGHT_WEIGHT) * env.step_dt)
            env.extras["log"]["Metrics/placement_cost_per_s"] = charge.mean() / env.step_dt
        num_impacts = self.landing_count.sum().clamp_min(1)
        env.extras["log"]["Metrics/landing_down_speed_mean"] = (
            self.landing_down_sum.sum() / num_impacts
        )
        env.extras["log"]["Metrics/landing_impact_cost_mean"] = (
            self.impact_cost.sum() / num_impacts
        )
        self.impact_cost.zero_()
        self.landing_count.zero_()
        self.landing_down_sum.zero_()
        num_landings = torch.sum(valid_landing.float())
        peak_metric = "Metrics/sole_peak_height_mean" if self.official_peak is not None else "Metrics/peak_height_mean"
        env.extras["log"][peak_metric] = torch.sum(
            self.peak_heights * valid_landing.float()
        ) / torch.clamp(num_landings, min=1)
        self.peak_heights = torch.where(
            first_contact,
            torch.zeros_like(self.peak_heights),
            self.peak_heights,
        )
        return cost


def sample_landing_motion(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Sample the existing landing reward's state at each physics substep."""
    term = env.reward_manager.get_term_cfg("landing_peak_height_error").func
    return term.sample_substep(env)


def joint_vel_quantized(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    quantum: float = JOINT_VEL_QUANTUM,
) -> torch.Tensor:
    """Quantize joint velocity to the hardware resolution in rad/s."""

    asset: Entity = env.scene[asset_cfg.name]
    jnt_ids = asset_cfg.joint_ids
    vel = asset.data.joint_vel[:, jnt_ids]
    default = asset.data.default_joint_vel
    if default is not None:
        vel = vel - default[:, jnt_ids]
    return torch.round(vel / float(quantum)) * float(quantum)


ACTOR_JOINT_DELAY_MIN_LAG = 2
ACTOR_JOINT_DELAY_MAX_LAG = 4
ACTOR_JOINT_DELAY_UPDATE_PERIOD = 64


class _ActorJointDelayState:
    """Delay positions and velocities together as one joint telemetry frame."""

    def __init__(self, env: ManagerBasedRlEnv) -> None:
        size = max(3, ACTOR_JOINT_DELAY_MAX_LAG + 1)
        self.num_envs = env.num_envs
        self.device = env.device
        self.history = CircularBuffer(
            max_len=size, batch_size=env.num_envs, device=env.device
        )
        self.lags = self._sample_lags(env.num_envs)
        self.steps = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        self.phases = torch.randint(
            0,
            ACTOR_JOINT_DELAY_UPDATE_PERIOD,
            (env.num_envs,),
            dtype=torch.long,
            device=env.device,
        )
        self.last_counter = -1
        self.delayed_pos: torch.Tensor | None = None
        self.delayed_vel: torch.Tensor | None = None

    def _sample_lags(self, count: int) -> torch.Tensor:
        return torch.randint(
            ACTOR_JOINT_DELAY_MIN_LAG,
            ACTOR_JOINT_DELAY_MAX_LAG + 1,
            (count,),
            dtype=torch.long,
            device=self.device,
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        elif isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long)

        self.history.reset(ids)
        touched = int(ids.numel())
        self.lags[ids] = self._sample_lags(touched)
        self.phases[ids] = torch.randint(
            0,
            ACTOR_JOINT_DELAY_UPDATE_PERIOD,
            (touched,),
            dtype=torch.long,
            device=self.device,
        )
        self.steps[ids] = 0
        self.last_counter = -1
        self.delayed_pos = None
        self.delayed_vel = None

    def advance(
        self,
        env: ManagerBasedRlEnv,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        counter = int(env.common_step_counter)
        if counter == self.last_counter:
            assert self.delayed_pos is not None and self.delayed_vel is not None
            return self.delayed_pos, self.delayed_vel

        self.history.append(torch.cat((joint_pos, joint_vel), dim=-1))
        update = (
            (self.steps + self.phases) % ACTOR_JOINT_DELAY_UPDATE_PERIOD == 0
        )
        sampled = self._sample_lags(env.num_envs)
        self.lags.copy_(torch.where(update, sampled, self.lags))
        self.steps += 1
        fleet = getattr(env, "_fleet_state", None)
        if fleet is not None:
            self.lags.copy_(fleet.joint_lags)
        delayed = self.history[self.lags]
        self.delayed_pos = delayed[:, : joint_pos.shape[-1]]
        self.delayed_vel = delayed[:, joint_pos.shape[-1] :]
        self.last_counter = counter
        return self.delayed_pos, self.delayed_vel


def _actor_joint_delay_state(env: ManagerBasedRlEnv) -> _ActorJointDelayState:
    state = getattr(env, "_actor_joint_delay_state", None)
    if state is None:
        state = _ActorJointDelayState(env)
        env._actor_joint_delay_state = state
    return state


class joint_pos_delayed:
    """Read biased joint positions and cache velocities from the same delayed frame."""

    def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
        del cfg
        self.env = env

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        _actor_joint_delay_state(self.env).reset(env_ids)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        biased: bool = True,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        pos = _joint_pos_rel(env, biased=biased, asset_cfg=asset_cfg)
        # The observation manager requests the shape before the delay buffer exists.
        if not hasattr(env, "observation_manager"):
            return pos
        vel = _joint_vel_rel(env, asset_cfg=asset_cfg)
        delayed_pos, _ = _actor_joint_delay_state(env).advance(env, pos, vel)
        return delayed_pos


class joint_vel_delayed:
    """Read quantized velocity from the delayed position frame. Only joint_pos_delayed resets the shared buffer."""

    def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
        self.env = env
        self.quantum = float(cfg.params.get("quantum", JOINT_VEL_QUANTUM))
        self.asset_cfg = cfg.params["asset_cfg"]
        del cfg.params["asset_cfg"]

    def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        if not hasattr(env, "observation_manager"):
            return joint_vel_quantized(env, self.asset_cfg, self.quantum)
        state = _actor_joint_delay_state(env)
        if state.last_counter != int(env.common_step_counter):
            pos = _joint_pos_rel(env, biased=True, asset_cfg=self.asset_cfg)
            vel = _joint_vel_rel(env, asset_cfg=self.asset_cfg)
            state.advance(env, pos, vel)
        assert state.delayed_vel is not None
        delayed_vel = state.delayed_vel
        return torch.round(delayed_vel / self.quantum) * self.quantum


class no_stepping_penalty:
    """Dimensionless command progress deficit and unprompted standing steps."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        self.env = env
        self.asset_cfg = cfg.params["asset_cfg"]
        self.num_envs = env.num_envs
        self.device = env.device
        self.step_dt = env.step_dt
        # Linear and yaw progress remain separate until normalized by command.
        self.progress_ema = torch.zeros(
            (env.num_envs, 2), dtype=torch.float32, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.progress_ema[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        command_name: str = "twist",
        command_threshold: float = 0.01,
        minimum_swing_time: float = MIN_VALID_SWING_TIME_S,
        asset_cfg: SceneEntityCfg | None = None,
    ) -> torch.Tensor:
        asset_cfg = self.asset_cfg if asset_cfg is None else asset_cfg
        command = env.command_manager.get_command(command_name)
        assert command is not None
        asset = env.scene[asset_cfg.name]
        lin_vel = asset.data.root_link_lin_vel_b[:, :2]
        ang_vel = asset.data.root_link_ang_vel_b[:, 2]
        lin_cmd = torch.linalg.vector_norm(command[:, :2], dim=-1)
        ang_cmd = torch.abs(command[:, 2])
        channel_active = torch.stack(
            (lin_cmd > command_threshold, ang_cmd > command_threshold), dim=-1
        )
        walking = channel_active.any(dim=-1)
        along_lin = torch.where(
            lin_cmd > 1.0e-6,
            (lin_vel * command[:, :2]).sum(dim=-1) / torch.clamp(lin_cmd, min=1.0e-6),
            torch.zeros_like(lin_cmd),
        )
        along_ang = torch.sign(command[:, 2]) * ang_vel
        speed_along = torch.stack((along_lin, along_ang), dim=-1)
        blend = self.step_dt / (PROGRESS_EMA_TAU_S + self.step_dt)
        self.progress_ema = torch.where(
            channel_active,
            self.progress_ema + blend * (speed_along - self.progress_ema),
            torch.zeros_like(self.progress_ema),
        )
        floor = PROGRESS_FLOOR_FRAC * torch.stack((lin_cmd, ang_cmd), dim=-1)
        floor = floor.clamp_min(1e-6)
        deficit = torch.clamp(
            (floor - self.progress_ema) / floor, 0.0, NO_PROGRESS_MAX_MULT
        ) * channel_active.float()
        # Normalize linear and angular speed errors in their own units.
        ceiling = (PROGRESS_CEIL_FRAC * torch.stack((lin_cmd, ang_cmd), dim=-1)).clamp_min(1e-6)
        overspeed = torch.clamp(
            (self.progress_ema - ceiling) / floor, 0.0, NO_PROGRESS_MAX_MULT
        ) * channel_active.float()
        deficit = deficit + overspeed
        no_progress = deficit.sum(dim=-1) / channel_active.sum(dim=-1).clamp_min(1)

        tracker = directional_step_state(env)
        tracker.update(
            env,
            sensor_name=sensor_name,
            asset_cfg=asset_cfg,
            command_name=command_name,
            command_threshold=command_threshold,
            minimum_swing_time=minimum_swing_time,
        )
        sensor = env.scene[sensor_name]
        current_air_time = sensor.data.current_air_time
        assert current_air_time is not None
        in_air = current_air_time > 0.0
        march = in_air
        if LANDING_STOP:
            remaining = env.command_manager.get_term(command_name).stop_remaining
            elapsed = (STOP_SETTLE_S - remaining).clamp_min(0.)
            # Only finish a swing already in the air at zero command; a new lift is priced.
            finishing = (remaining > 0.) & (elapsed < .30)
            march = in_air & ~(finishing[:, None] & (current_air_time > elapsed[:, None] + .5 * env.step_dt))
        standing_march = march.float().sum(dim=-1) * (~walking).float()
        rescue_active = rescue_exemption(env)
        standing_march *= (~rescue_active).float()
        recovery_scale = torch.where(recovery_state(env).active, 0.35, 1.0)
        no_progress = no_progress * recovery_scale
        # Continuous return-to-rest gradient, including after a rescue step.
        # It prices measured body motion, not faster policy updates or a delay.
        settling = (~walking) * recovery_scale * (
            0.10 * (lin_vel / 0.08).square().sum(-1)
            + 0.05 * (asset.data.root_link_ang_vel_b[:, :2] / 0.35).square().sum(-1)
        )
        cost = no_progress + standing_march + settling
        if hasattr(env, "extras"):
            env.extras["log"]["Metrics/no_progress_mean"] = no_progress.mean()
            env.extras["log"]["Metrics/standing_settling_cost"] = settling.mean()
            env.extras["log"]["Metrics/progress_linear_speed_mean"] = self.progress_ema[:, 0].mean()
            env.extras["log"]["Metrics/progress_yaw_rate_mean"] = self.progress_ema[:, 1].mean()
            env.extras["log"]["Metrics/directional_landing_frac"] = (
                tracker.directional_landing.float().mean()
            )
            physical_landing = tracker.landing.any(dim=-1)
            env.extras["log"]["Metrics/valid_landing_frac"] = (
                tracker.valid_landing.any(dim=-1).float().sum()
                / torch.clamp(physical_landing.float().sum(), min=1.0)
            )
            env.extras["log"]["Metrics/rescue_active_frac"] = (
                rescue_active.float().mean()
            )
        return cost


def angles_in_phase(q, opposite_hip):
    """Agreement of each shoulder with the contralateral leg, weighted separately by caller."""
    sign = opposite_hip.sign()
    return 0.5 * ((q[..., 0] * sign > 0).float() + (q[..., 1] * sign < 0).float())


class shoulder_swing_antiphase:
    """Arm moments with speed/acceleration-consistent energy references.

    Position variance rejects a stationary offset and tiny fast chatter. The
    two-sided energy error also prices insufficient motion. Cap its
    sinusoidal reference by the existing shoulder motion budgets; this is not
    a torque-feasibility guarantee or a prescribed arm-leg phase.
    All state is reward-only, updated once per policy frame and reset per env.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        self.ids = tuple(self.asset.joint_names.index(name) for name in
                         ("left_arm_shoulder_pitch_joint", "right_arm_shoulder_pitch_joint"))
        default = self.asset.data.default_joint_pos
        self.default = (default[0] if default.dim() == 2 else default)[list(self.ids)]
        self.command_name = cfg.params.get("command_name", "twist")
        self.amplitude = float(cfg.params["amplitude"])
        self.omega = 2.0 * math.pi * float(cfg.params["frequency"])
        self.alpha = 1.0 - math.exp(-env.step_dt / cfg.params["moment_time_constant_s"])
        self.center_weight = float(cfg.params["center_weight"])
        self.mean = torch.zeros((env.num_envs, 2), device=env.device)
        self.position_moment = torch.zeros_like(self.mean)
        self.velocity_moment = torch.zeros_like(self.mean)
        self.last_counter: int | None = None
        self.hip_ids = [
            self.asset.joint_names.index(f"{side}_leg_hip_pitch_joint")
            for side in ("left", "right")
        ]
        self.leg_swing = torch.zeros(env.num_envs, device=env.device)
        self.walk_blend = torch.zeros_like(self.leg_swing)
        if STANCE_ARM:
            self.last_cycle_period = torch.zeros_like(self.leg_swing)
            self.filtered_vx = torch.zeros_like(self.leg_swing)
            self.walk_direction = torch.zeros_like(self.leg_swing)
            self.walk_alpha = -math.expm1(-env.step_dt / ARM_WALK_FILTER_S)
        if PHASE_ARM:
            self.hip_phase_rate = torch.zeros_like(self.leg_swing)
        self.cycle_min_frames = math.ceil(0.32 / env.step_dt)
        self.cycle_max_frames = math.floor(1.28 / env.step_dt)
        self.cycle_min_half_frames = math.ceil(0.12 / env.step_dt)
        self.cycle_env_ids = torch.arange(env.num_envs, device=env.device)
        self.cycle_slots = torch.arange(self.cycle_max_frames, device=env.device)
        self.cycle_q = self.mean.new_zeros((env.num_envs, self.cycle_max_frames, 2))
        self.cycle_phase = self.mean.new_zeros((env.num_envs, self.cycle_max_frames))
        self.cycle_count = torch.zeros_like(self.cycle_env_ids)
        self.cycle_previous_count = torch.zeros_like(self.cycle_count)
        self.cycle_next_slot = torch.zeros_like(self.cycle_count)
        self.cycle_foot = torch.zeros_like(self.cycle_count)
        self.cycle_direction = torch.zeros_like(self.leg_swing)

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.mean[ids] = 0.0
        self.position_moment[ids] = 0.0
        self.velocity_moment[ids] = 0.0
        self.leg_swing[ids] = 0.0
        self.walk_blend[ids] = 0.0
        if STANCE_ARM:
            self.last_cycle_period[ids] = 0.
            self.filtered_vx[ids] = 0.
            self.walk_direction[ids] = 0.
        if PHASE_ARM:
            self.hip_phase_rate[ids] = 0.
        self.cycle_count[ids] = 0
        self.cycle_previous_count[ids] = 0
        self.cycle_next_slot[ids] = 0
        self.cycle_foot[ids] = 0
        self.cycle_direction[ids] = 0.0

    def _arm_cycle_bonus(self, env, q, target, direction, stable):
        touchdown = directional_step_state(env).directional_landing
        foot = (touchdown[:, 0].long() - touchdown[:, 1].long()) * stable
        landed = foot != 0
        active = stable & (self.cycle_direction == direction)
        active &= (self.cycle_count > 0) & (self.cycle_count < self.cycle_max_frames)
        opposite = landed & active & (foot == -self.cycle_foot) & (self.cycle_count >= self.cycle_min_half_frames)
        # Each alternating touchdown can score the most recent two half-cycles.
        total = self.cycle_previous_count + self.cycle_count
        bounded = (total >= self.cycle_min_frames) & (total <= self.cycle_max_frames)
        completed = opposite & bounded & (self.cycle_previous_count > 0)
        if STANCE_ARM:
            self.last_cycle_period.masked_fill_(~active | (landed & ~opposite), 0.)
            self.last_cycle_period.copy_(torch.where(completed, total * env.step_dt, self.last_cycle_period))
        ids = completed.nonzero(as_tuple=True)[0]
        count = total[ids]
        age = (self.cycle_next_slot[ids, None] - 1 - self.cycle_slots[None, :]) % self.cycle_max_frames
        used = age < count[:, None]
        angles = self.cycle_q[ids].masked_fill(~used[..., None], torch.inf).sort(dim=1).values
        rank = (count[:, None] - 1) * q.new_tensor([0.1, 0.9])
        lower = rank.floor().long()
        upper = rank.ceil().long()
        quantiles = torch.lerp(
            angles.gather(1, lower[..., None].expand(-1, -1, 2)),
            angles.gather(1, upper[..., None].expand(-1, -1, 2)),
            (rank - lower)[..., None],
        )
        # Negative pitch is forward; settle both sides of each shoulder separately.
        forward = -quantiles[:, 0]
        backward = quantiles[:, 1]
        half_target = target
        target = target[ids, None].clamp_min(1e-4)
        attainment = (torch.stack((forward, backward), dim=1) / target[:, None]).clamp(0.0, 1.0)
        weaker = attainment.amin(dim=1)
        score = ARM_WEAKER_SWING_WEIGHT * weaker + (1.0 - ARM_WEAKER_SWING_WEIGHT) * attainment.mean(dim=1)
        # Pay for the newly completed half only so overlap doesn't double the budget.
        bonus = q.new_zeros(q.shape[0])
        phase = self.cycle_phase[ids]
        weights = (phase.abs() > 0.025).float() * used
        agreement = (angles_in_phase(self.cycle_q[ids], phase) * weights).sum(1)
        agreement = agreement / weights.sum(1).clamp_min(1e-6)
        bonus[ids] = ARM_CYCLE_REWARD_SCALE * self.cycle_count[ids] * score.mean(-1) * agreement
        # Credit the preceding half-step by the actual contralateral hip sign.
        # Positive sustained excursions earn credit; brief spikes earn little.
        half_ids = opposite.nonzero(as_tuple=True)[0]
        half_age = (self.cycle_next_slot[half_ids, None] - 1 - self.cycle_slots[None, :]) % self.cycle_max_frames
        half_phase = self.cycle_phase[half_ids]
        usable = (half_age < self.cycle_count[half_ids, None]) & (half_phase.abs() > .025)
        signs = torch.stack((half_phase.sign(), -half_phase.sign()), dim=-1)
        scaled = self.cycle_q[half_ids] * signs / half_target[half_ids, None, None].clamp_min(1e-4)
        half_score = (scaled.clamp(0, 1).mean(-1) * usable).sum(-1) / self.cycle_count[half_ids]
        bonus *= .5
        bonus[half_ids] += .5 * ARM_CYCLE_REWARD_SCALE * self.cycle_count[half_ids] * half_score
        recording = active | landed
        slot = torch.where(active, self.cycle_next_slot, 0)
        self.cycle_q[self.cycle_env_ids, slot] = q
        self.cycle_phase[self.cycle_env_ids, slot] = self.leg_swing
        self.cycle_next_slot.copy_(torch.where(recording, (slot + 1) % self.cycle_max_frames, 0))
        self.cycle_previous_count.copy_(torch.where(
            landed, torch.where(opposite, self.cycle_count, 0),
            torch.where(active, self.cycle_previous_count, 0),
        ))
        self.cycle_count.copy_(torch.where(landed, 1, torch.where(active, self.cycle_count + 1, 0)))
        self.cycle_direction.copy_(torch.where(recording, direction, 0.0))
        self.cycle_foot.copy_(torch.where(landed, foot, torch.where(active, self.cycle_foot, 0)))
        divisor = completed.sum().clamp_min(1)
        log = env.extras["log"]
        log["Metrics/arm_cycle_forward_deg"] = torch.rad2deg(forward.mean(-1).sum()) / divisor
        log["Metrics/arm_cycle_backward_deg"] = torch.rad2deg(backward.mean(-1).sum()) / divisor
        log["Metrics/arm_cycles_completed"] = completed.float().mean()
        return bonus

    def _coordinated_cost(self, env, command, q, factor, update):
        hip = self.asset.data.joint_pos[:, self.hip_ids]
        # Both hip and shoulder pitch axes point along body +Y. Both forward
        # joint rotations are negative, so match the opposite hip's sign.
        opposite = 0.5 * (hip[:, 1] - hip[:, 0])
        vx = self.asset.data.root_link_lin_vel_b[:, 0]
        recovering = rescue_exemption(env)
        walking = (command[:, 0].abs() >= 0.08) & (command[:, 2].abs() <= 0.05)
        walking &= ~recovering
        if STANCE_ARM:
            direction = command[:, 0].sign() * walking
            if update:
                continuing = walking & (direction == self.walk_direction)
                self.filtered_vx.copy_(torch.where(continuing, torch.lerp(self.filtered_vx, vx, self.walk_alpha), 0.))
                self.walk_blend.masked_fill_(~continuing, 0.)
                self.walk_direction.copy_(direction)
            vx = self.filtered_vx
        walking &= vx * command[:, 0].sign() >= 0.055
        if update:
            if PHASE_ARM:
                # Derivative of the same filtered hip difference used for phase.
                self.hip_phase_rate.copy_((opposite - self.leg_swing) * (.45 / env.step_dt))
            self.leg_swing.lerp_(opposite, 0.45)
            self.walk_blend.lerp_(walking.float(), 0.12)
            self.walk_blend.masked_fill_(recovering, 0.0)
        iteration = curriculum_iters(env)
        amplitude = arm_cycle_target(iteration)
        # Phase constrains the side of neutral. The event below scores the four
        # excursions, without multiplying amplitude by the hip range.
        phase = self.leg_swing.sign()
        direction_error = torch.stack((-phase * q[:, 0], phase * q[:, 1]), dim=-1)
        cost = (direction_error.clamp_min(0.0) / amplitude).square().mean(-1)
        cost *= (self.leg_swing.abs() > 0.025)
        blend = course_ramp(iteration, 3500, 7000) * self.walk_blend * walking
        bonus = torch.zeros_like(cost)
        if update:
            stable = (self.walk_blend >= 0.65) & walking
            target = amplitude * factor
            dense_ramp = course_ramp(iteration, *ARM_DENSE_RAMP) if STANCE_ARM else 0.
            if dense_ramp:
                # Physical amplitude limit for a sinusoid at the last observed cadence.
                seconds_per_radian = self.last_cycle_period / (2 * math.pi)
                budget = gait_schedule(iteration)
                feasible = torch.minimum(budget["shoulder_speed"] * seconds_per_radian,
                                         budget["shoulder_accel"] * seconds_per_radian.square())
                measured_period = self.last_cycle_period > 0.
                target = torch.where(measured_period, torch.lerp(target, torch.minimum(target, feasible), dense_ramp), target)
            bonus = self._arm_cycle_bonus(env, q, target, command[:, 0].sign(), stable)
            if PHASE_ARM:
                # Hip difference and its quadrature define a unit phase waveform,
                # independent of hip excursion, at the measured alternating cadence.
                seconds_per_rad = self.last_cycle_period / (2. * math.pi)
                radius = torch.hypot(self.leg_swing, self.hip_phase_rate * seconds_per_rad)
                phase = self.leg_swing / radius.clamp_min(.05)
                reference = target[:, None] * torch.stack((phase, -phase), -1)
                recent = stable & (self.last_cycle_period > 0.) & (
                    self.cycle_count <= 1.5 * self.cycle_previous_count)
                error = (q - reference) / math.radians(8.)
                neutral = reference / math.radians(8.)
                # Zero net credit for holding neutral at any phase.
                phase_bonus = ARM_CYCLE_REWARD_SCALE * (soft_excess(neutral.abs()) - soft_excess(error.abs())).mean(-1)
                phase_share = dense_ramp if LANDING_STOP else 1.
                if FRESH_SUPPORT:
                    # Full phase attainment cannot exceed one event-budget unit per frame.
                    phase_bonus = phase_bonus.clamp_max(ARM_CYCLE_REWARD_SCALE)
                    phase_share *= .60
                bonus = torch.lerp(bonus, phase_bonus * recent, phase_share)
                cost *= 1. - phase_share * recent.float()
                log = env.extras["log"]
                log["Metrics/arm_effective_target_deg"] = (torch.rad2deg(target) * recent).sum() / recent.sum().clamp_min(1)
                log["Metrics/arm_phase_eligible"] = recent.float().mean()
                if FRESH_SUPPORT:
                    for label, sign in (("forward", 1.), ("reverse", -1.)):
                        walking_dir = walking & (command[:, 0] * sign > 0)
                        eligible_dir = recent & walking_dir
                        log[f"Metrics/arm_phase_eligible_{label}"] = eligible_dir.sum() / walking_dir.sum().clamp_min(1)
                        log[f"Metrics/arm_phase_error_{label}_deg"] = (
                            torch.rad2deg((q-reference).abs()).mean(-1) * eligible_dir
                        ).sum() / eligible_dir.sum().clamp_min(1)
                log["Metrics/arm_phase_error_deg"] = (torch.rad2deg((q-reference).abs()).mean(-1) * recent).sum() / recent.sum().clamp_min(1)
            elif dense_ramp:
                phase_level = (self.leg_swing / .12).clamp(-1., 1.)
                signs = torch.stack((phase_level.sign(), -phase_level.sign()), dim=-1)
                # No credit at neutral or on the wrong side. Credit stops growing
                # beyond the phase envelope; full-cycle quantiles still price amplitude.
                attainment = (q * signs / target[:, None].clamp_min(1e-4)).clamp_min(0.)
                attainment = torch.minimum(attainment, phase_level.abs()[:, None]).mean(-1)
                recent_step = (self.last_cycle_period > 0.) & (
                    self.cycle_count <= 1.5 * self.cycle_previous_count)
                dense = ARM_CYCLE_REWARD_SCALE * attainment * recent_step * stable
                bonus = torch.lerp(bonus, dense, ARM_DENSE_SHARE * dense_ramp)
                eligible = stable & recent_step
                log = env.extras["log"]
                log["Metrics/arm_dense_eligible_frac"] = eligible.float().mean()
                log["Metrics/arm_effective_target_deg"] = (
                    torch.rad2deg(target) * eligible).sum() / eligible.sum().clamp_min(1)

            if E_WALK:
                # Existing quantile and dense scores are angle / target. At larger
                # targets keep their small-angle slope fixed at the 8 degree value.
                bonus *= (target / ARM_SCORE_REFERENCE).clamp(1., 15. / 8.)
            ramp = ae_ramp(env, AE_ARM_START, AE_ARM_CHECK)
            if AE_HEADING_REPAIR and not getattr(env, "ae_arm_enabled", False):
                ramp = 0.
            if ramp:
                # Use the last valid half-step to keep the reference within the
                # existing speed and acceleration budgets. This is reward-only.
                period = (2 * env.step_dt * self.cycle_previous_count).clamp_min(.32)
                seconds_per_radian = period / (2 * math.pi)
                target_deg = 8. + 2. * ae_ramp(env, AE_ARM_CHECK, AE_ARM_CHECK + 250)
                if getattr(env, "ae_full_arm_enabled", False):
                    target_deg += 5. * ae_ramp(env, AE_ARM_CHECK, AE_ARM_START + 1000)
                reference = torch.minimum(3. * seconds_per_radian, 30. * seconds_per_radian.square())
                reference = reference.clamp_max(math.radians(target_deg)) * factor
                phase_level = (self.leg_swing / .12).clamp(-1., 1.)
                phase_pair = torch.stack((phase_level, -phase_level), dim=-1)
                error = (q - reference[:, None] * phase_pair).abs()
                attainment = (1. - error / reference[:, None].clamp_min(.02)).clamp(0., 1.)
                valid_step = stable & (self.cycle_previous_count >= self.cycle_min_half_frames)
                share = .25 * ramp * valid_step
                bonus = (1. - share) * bonus + share * ARM_CYCLE_REWARD_SCALE * (
                    phase_level.abs() * attainment.mean(-1)
                )
        env.extras["log"]["Metrics/arm_phase_target_half_range_deg"] = q.new_tensor(math.degrees(amplitude))
        env.extras["log"]["Metrics/arm_wrong_phase_cost"] = (cost * blend).sum() / blend.sum().clamp_min(1.0)
        return cost, blend, bonus

    def __call__(self, env: ManagerBasedRlEnv, **params) -> torch.Tensor:
        del params
        command = env.command_manager.get_command(self.command_name)
        factor = shoulder_pitch_scale_factor(command)
        q = self.asset.data.joint_pos[:, self.ids] - self.default
        dq = self.asset.data.joint_vel[:, self.ids]
        counter = int(env.common_step_counter)
        update = counter != self.last_counter
        if update:
            with torch.no_grad():
                self.mean.lerp_(q, self.alpha)
                self.position_moment.lerp_(q.square(), self.alpha)
                self.velocity_moment.lerp_(dq.square(), self.alpha)
            self.last_counter = counter
        amplitude = self.amplitude * factor
        variance_ref = 0.5 * amplitude.square()
        variance = (self.position_moment - self.mean.square()).clamp_min(0.0)
        angle_cost = ((variance - variance_ref[:, None])
                      / (variance_ref[:, None] + 0.01**2)).square().mean(-1)
        motion = env.reward_manager.get_term_cfg("target_angle_smoothness").func
        columns = list(motion.shoulder_speed_columns)
        speed_budget = motion.speed_limits[columns].amin()
        accel_budget = motion.accel_reference[columns].amin()
        # For q=A*sin(w*t): E[dq^2]=(w*A)^2/2 and peak |ddq|=w^2*A.
        # Use the same runtime budgets as the motion reward, including its course.
        velocity_ref = torch.minimum(self.omega**2 * variance_ref, 0.5 * speed_budget.square())
        velocity_ref = torch.minimum(velocity_ref, 0.5 * amplitude * accel_budget)
        velocity_cost = ((self.velocity_moment - velocity_ref[:, None])
                         / (velocity_ref[:, None] + 0.10**2)).square().mean(-1)
        center = self.mean.square().mean(-1) / (amplitude.square() + 0.02**2)
        opposition = (q.sum(-1).square() / (amplitude.square() + 0.02**2)
                      + dq.sum(-1).square() / (2.0 * velocity_ref + 0.10**2))
        relief = torch.where(recovery_state(env).active, 0.35, 1.0)
        cost = angle_cost + 0.25 * velocity_cost + self.center_weight * center + 0.10 * opposition
        if curriculum_iters(env) >= 3500:
            coordinated_cost, blend, cycle_bonus = self._coordinated_cost(env, command, q, factor, update)
            cost = torch.lerp(cost, coordinated_cost + self.center_weight * center - cycle_bonus, blend)
        cost = factor * relief * cost
        log = env.extras["log"]
        log["Metrics/arm_swing_rms_rad"] = variance.sqrt().mean()
        log["Metrics/arm_target_rms_rad"] = variance_ref.sqrt().mean()
        log["Metrics/arm_center_abs_rad"] = self.mean.abs().mean()
        log["Metrics/arm_reference_peak_speed_rad_s"] = (2.0 * velocity_ref).sqrt().mean()
        log["Metrics/arm_velocity_energy_cost"] = velocity_cost.mean()
        return cost


def hold_joints_at_default(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
) -> None:
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return
    asset: Entity = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        joint_ids = list(range(len(asset.indexing.joint_ids)))[joint_ids]
    eids = env_ids.to(device=env.device, dtype=torch.long)
    jids = torch.as_tensor(joint_ids, device=env.device, dtype=torch.long)
    defaults = asset.data.default_joint_pos[eids][:, jids]
    asset.data.joint_pos_target[eids[:, None], jids] = defaults


@requires_model_fields("dof_frictionloss", "dof_damping")
def expand_bam_friction_fields(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
) -> None:
    del env, env_ids


class push_curriculum:
    """Update the push event bounds once per PPO iteration."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
        del env
        self.label: str = str(cfg.params["label"])
        self.term: str = str(cfg.params["term"])
        self._last_iter = -1

    def __call__(
        self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, **params: object
    ) -> dict:
        del env_ids, params
        iters = curriculum_iters(env)
        x, y, yaw, tilt = push_magnitudes(iters)
        if iters != self._last_iter:
            self._last_iter = iters
            term_cfg = env.event_manager.get_term_cfg(self.term)
            term_cfg.params["velocity_range"] = push_velocity_range(x, y, yaw, tilt)
        return {"x_abs": x, "y_abs": y, "yaw_abs": yaw, "tilt_abs": tilt}


_TRACK_STD_TERMINAL = 0.10
LINEAR_TRACK_STD_KEYFRAMES: tuple[tuple[int, float], ...] = (
    (0, 0.15811388300841897),
    (4_000, 0.12),
    (8_000, _TRACK_STD_TERMINAL),
)


def linear_track_std_for_iters(iters: int) -> float:
    """Interpolate the velocity tracking width between curriculum keyframes."""
    frames = LINEAR_TRACK_STD_KEYFRAMES
    if iters <= frames[0][0]:
        return frames[0][1]
    for (i0, v0), (i1, v1) in itertools.pairwise(frames):
        if iters <= i1:
            return v0 + (v1 - v0) * (iters - i0) / max(i1 - i0, 1)
    return frames[-1][1]


class sigma_curriculum:
    """Anneal the linear velocity tracking width."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
        del env
        self.term: str = str(cfg.params["term"])
        self._last_iter = -1

    def __call__(
        self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, **params: object
    ) -> dict:
        del env_ids, params
        iters = curriculum_iters(env)
        std = linear_track_std_for_iters(iters)
        if iters != self._last_iter:
            self._last_iter = iters
            env.reward_manager.get_term_cfg(self.term).params["std"] = std
        return {"std": std}


class TurnMixVelocityCommand(UniformVelocityCommand):
    """Sample standing, turning and walking, optionally reserving pure body-y steps."""

    cfg: TurnMixVelocityCommandCfg

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        """Expose the three command axes, including fixed and narrow M1_EDU ranges."""
        from viser import Icon

        sliders = []
        with server.gui.add_folder(name.capitalize()):
            self._joystick_enabled = server.gui.add_checkbox("Enable", initial_value=False)
            for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
                low, high = getattr(self.cfg.ranges, axis)
                if low == high:
                    sliders.append(server.gui.add_number(axis, initial_value=low, disabled=True))
                    continue
                limit = max(abs(low), abs(high))
                scale = server.gui.add_slider(
                    f"Max {axis}", initial_value=limit, min=min(0.1, limit),
                    max=max(10.0, limit), step=min(0.1, limit),
                )
                slider = server.gui.add_slider(
                    axis, min=low, max=high, initial_value=min(high, max(low, 0.0)),
                    step=min(0.05, (high - low) / 10),
                )
                sliders.append(slider)

                @scale.on_update
                def _resize(event, control=slider, lower=low / limit, upper=high / limit):
                    control.min = lower * event.target.value
                    control.max = upper * event.target.value
                    control.value = min(control.max, max(control.min, control.value))

            zero = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

            @zero.on_click
            def _zero(_event):
                for control in sliders:
                    if not control.disabled:
                        control.value = min(control.max, max(control.min, 0.0))

        self._joystick_sliders = sliders
        self._joystick_get_env_idx = get_env_idx

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if LANDING_STOP:
            self.stop_ramp_vx = torch.zeros(self.num_envs, device=self.device)
            self.stop_remaining = torch.zeros_like(self.stop_ramp_vx)
            if LOAD_TURN:
                self.reverse_stop = torch.zeros_like(self.stop_remaining, dtype=torch.bool)

    def _update_command(self):
        super()._update_command()
        if LANDING_STOP:
            dt = self._env.step_dt
            self.stop_ramp_vx.copy_(limit_velocity_command(
                self.stop_ramp_vx, torch.zeros_like(self.stop_ramp_vx),
                self.stop_ramp_vx.new_tensor(STOP_ACCEL), dt))
            self.vel_command_b[:, 0] += self.stop_ramp_vx
            self.stop_remaining.sub_(dt).clamp_min_(0.)

    @staticmethod
    def _active_turn(magnitude):
        draw = torch.rand_like(magnitude)
        if FLAT_COURSE:
            anchors = magnitude.new_tensor(FLAT_TURN_ANCHORS)
            slot = (draw * 10).long()
            return torch.where(slot < len(anchors), anchors[slot.clamp_max(len(anchors) - 1)], magnitude)
        return torch.where(draw < .10, .16, torch.where(draw < .20, .18,
                           torch.where(draw < .30, .20, magnitude.clamp_min(.150001))))

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if LANDING_STOP:
            previous = self.vel_command_b[env_ids]
            was_moving = (~self.is_standing_env[env_ids] & (self.command_counter[env_ids] > 0)
                          & (previous.abs().amax(-1) >= .05))
        super()._resample_command(env_ids)
        if LANDING_STOP:
            stopping = was_moving & self.is_standing_env[env_ids] & (curriculum_iters(self._env) >= TURN_CREDIT_RAMP[0])
            ramp = stopping & (previous[:, 0].abs() >= .05) & (previous[:, 2].abs() <= .05)
            ramp &= torch.rand_like(previous[:, 0]) < .5
            self.stop_ramp_vx[env_ids] = previous[:, 0] * ramp
            self.stop_remaining[env_ids] = stopping * STOP_SETTLE_S + self.stop_ramp_vx[env_ids].abs() / STOP_ACCEL
            if LOAD_TURN:
                self.reverse_stop[env_ids] = stopping & (previous[:, 0] <= -.05) & (previous[:, 1:].abs().amax(-1) <= .05)
        if len(env_ids) == 0:
            return

        eligible = ~self.is_standing_env[env_ids]
        turn_mask = torch.zeros_like(eligible)
        if self.cfg.rel_turn_envs > 0.0:
            draw = torch.empty(len(env_ids), device=self.device)
            turn_mask = (
                draw.uniform_(0.0, 1.0) < self.cfg.rel_turn_envs
            ) & eligible
            turn_ids = env_ids[turn_mask]
            if len(turn_ids) > 0:
                lo, hi = self.cfg.turn_wz_range
                slow_course = curriculum_iters(self._env) >= TURN_CREDIT_RAMP[0]
                lower = lo if slow_course or FLAT_COURSE else max(lo, 0.15)
                mag = torch.empty(len(turn_ids), device=self.device).uniform_(lower, hi)
                if FRESH_SUPPORT or HIP_GAIT:
                    mag = self._active_turn(mag)
                elif slow_course:
                    draw = torch.rand_like(mag)
                    mag = torch.where(draw < 0.12, lo, torch.where(draw < 0.24, max(lo, 0.15), mag))
                sign = torch.where(
                    torch.rand(len(turn_ids), device=self.device) < 0.5, -1.0, 1.0
                )
                self.vel_command_b[turn_ids, 0] = 0.0
                self.vel_command_b[turn_ids, 1] = 0.0
                self.vel_command_b[turn_ids, 2] = mag * sign
                self.is_forward_env[turn_ids] = False
                self.is_heading_env[turn_ids] = False

        walk_ids_mask = eligible & ~turn_mask
        ids = env_ids[walk_ids_mask]
        if len(ids):
            # Full support plus extra slow and endpoint samples; no speed floor.
            draw = torch.rand(len(ids), device=self.device)
            sampled = self.vel_command_b[ids, 0]
            low, high = self.cfg.ranges.lin_vel_x
            if FLAT_COURSE:
                mode = torch.rand_like(sampled)
                # Conditional on a longitudinal sample: 40% forward, 20% back,
                # then four equal signed arcs. Lateral rows are reserved below.
                straight = mode < .60
                forward = (mode < .40) | ((mode >= .60) & (mode < .80))
                speed = torch.empty_like(sampled).uniform_(.06, high)
                speeds = sampled.new_tensor((.06, .10, .15, high))
                slot = (draw * 10).long()
                speed = torch.where(slot < len(speeds), speeds[slot.clamp_max(len(speeds) - 1)], speed)
                sampled = torch.where(forward, speed, -speed)
            else:
                slow = torch.empty_like(sampled).uniform_(max(low, -0.04), min(high, 0.04))
                sampled = torch.where(draw < 0.35, slow, sampled)
                sampled = torch.where(draw > 0.90, torch.where(sampled < 0, low, high), sampled)
                straight = torch.rand_like(sampled) < .5
            self.vel_command_b[ids, 0] = sampled
            self.vel_command_b[ids[straight], 2] = 0.0
            if (FRESH_SUPPORT or HIP_GAIT) and self.cfg.training_deadband is not None:
                # Raw in-band stick offsets still teach straight walking.
                yaw = torch.empty_like(sampled).uniform_(-1., 1.)
                quiet_yaw = torch.where(draw < .5, yaw * self.cfg.training_deadband[2], 0.)
                lo, hi = self.cfg.turn_wz_range
                curve = self._active_turn(lo + yaw.abs() * (hi - lo)) * yaw.sign()
                self.vel_command_b[ids, 2] = torch.where(straight, quiet_yaw, curve)
                self.is_heading_env[ids] = False
                self.is_world_env[ids] = False
            if self.cfg.rel_lateral_envs > 0.0:
                lateral = torch.rand(len(ids), device=self.device) < self.cfg.rel_lateral_envs
                side_ids = ids[lateral]
                self.vel_command_b[ids[~lateral], 1] = 0.
                vy = self.vel_command_b[side_ids, 1]
                lo, hi = self.cfg.ranges.lin_vel_y
                # Reuse the endpoint draw of the unused x command on these rows.
                pick = draw[lateral]
                if (FRESH_SUPPORT or HIP_GAIT) and self.cfg.training_deadband is not None:
                    # Standing samples cover neutral. Every reserved side request is active.
                    sign = torch.where(vy < 0., -1., 1.)
                    band = self.cfg.training_deadband[1]
                    magnitude = (band + (hi - band) * vy.abs() / hi).clamp_min(band + 1e-6)
                    magnitude = torch.where(pick < .1, .04, torch.where(pick < .2, .06,
                                            torch.where(pick > .9, hi, magnitude)))
                    vy = sign * magnitude
                else:
                    vy = torch.where(pick > .90, torch.where(vy < 0., lo, hi), vy)
                self.vel_command_b[side_ids, 1] = vy
                self.vel_command_b[side_ids, 0] = 0.
                self.vel_command_b[side_ids, 2] = 0.
                self.is_world_env[side_ids] = False
                self.is_heading_env[side_ids] = False
                self.is_forward_env[side_ids] = False

            arc_gain = turn_refinement_gain(self._env, "arc")
            if arc_gain > 0.:
                vx, vy, wz = self.vel_command_b[ids].unbind(1)
                refine = (vx.abs() > .03) & (vy == 0.) & (wz.abs() > .15)
                refine &= torch.rand_like(vx) < .25 * arc_gain
                anchors = torch.rand((2, len(ids)), device=vx.device)
                x_anchor = torch.where(anchors[0] < .5, .10, .20) * vx.sign()
                w_anchor = torch.where(anchors[1] < .5, .16, .20) * wz.sign()
                self.vel_command_b[ids, 0] = torch.where(refine, x_anchor, vx)
                self.vel_command_b[ids, 2] = torch.where(refine, w_anchor, wz)

        walking_or_turning = env_ids[eligible]
        self.vel_command_w[walking_or_turning] = self.vel_command_b[walking_or_turning]


def requested_velocity(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Continuous body-frame request as seen by the deployed actor."""
    return env.command_manager.get_term(command_name).requested_velocity


class DeadbandVelocityCommand(TurnMixVelocityCommand):
    """Keep the policy input continuous while all rewards share a per-axis target."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.deadband = self.vel_command_b.new_tensor(cfg.training_deadband)
        self.standing_request = torch.zeros_like(self.vel_command_b)
        self.requested_velocity = torch.zeros_like(self.vel_command_b)
        self._target = torch.zeros_like(self.vel_command_b)
        if FLAT_COURSE:
            self.straight_age = torch.zeros_like(self._target[:, 0])
            self.straight_sign = torch.zeros_like(self.straight_age)
            for name in ("forward", "reverse", "forward_left", "forward_right",
                         "reverse_left", "reverse_right", "straight_after_6s"):
                self.metrics[f"{name}_seconds"] = torch.zeros_like(self.straight_age)
        if FRESH_SUPPORT:
            for name in ("lateral_active_left", "lateral_active_right", "lateral_in_band"):
                self.metrics[name] = torch.zeros_like(self._target[:, 0])

    @property
    def command(self):
        return self._target

    def _refresh_target(self, ids):
        # The parent writes exact zero for standing; keep the stop ramp when present.
        raw = self.vel_command_b[ids]
        request = torch.where(raw == 0, self.standing_request[ids], raw)
        self.requested_velocity[ids] = request
        self._target[ids] = torch.where(request.abs() <= self.deadband, 0., request)

    def _resample_command(self, env_ids):
        if LOAD_TURN:
            prior = self.command[env_ids]
            was_reverse = (self.command_counter[env_ids] > 0) & (prior[:, 0] <= -.05) & (prior[:, 1:].abs().amax(-1) <= .05)
        if FLAT_COURSE:
            # CommandTerm.reset clears the counter before sampling a new episode.
            reset_ids = env_ids[self.command_counter[env_ids] == 0]
            self.straight_age[reset_ids] = 0.
            self.straight_sign[reset_ids] = 0.
        super()._resample_command(env_ids)
        self.standing_request[env_ids] = 0.
        standing = env_ids[self.is_standing_env[env_ids]]
        self.vel_command_b[standing] = 0.
        # Hold one near-neutral stick position per interval; retain exact-zero trials.
        near_zero = standing[torch.rand(len(standing), device=self.device) < .5]
        offsets = torch.rand((len(near_zero), 3), device=self.device) * 2. - 1.
        self.standing_request[near_zero] = offsets * self.deadband
        self._refresh_target(env_ids)
        if LOAD_TURN:
            neutral = was_reverse & ~self.is_standing_env[env_ids] & (self.command[env_ids] == 0).all(-1)
            self.reverse_stop[env_ids] |= neutral
            self.stop_remaining[env_ids] = torch.where(neutral, STOP_SETTLE_S, self.stop_remaining[env_ids])

    def compute(self, dt):
        super().compute(dt)
        # Apply the deadband after the parent updates frame transforms and stop ramps.
        self._refresh_target(slice(None))

    def _update_metrics(self):
        steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        robot = self.robot.data
        if FLAT_COURSE:
            vx, vy, wz = self.command.unbind(1)
            dt = self._env.step_dt
            walking = (vy == 0.) & (self.stop_remaining <= 0.)
            straight = walking & (wz == 0.) & (vx != 0.)
            direction = straight * vx.sign()
            self.straight_age.copy_(torch.where(direction == self.straight_sign, self.straight_age, 0.) + dt * straight)
            self.straight_sign.copy_(direction)
            self.metrics["straight_after_6s_seconds"] += (self.straight_age >= 6.) * dt
            for name, segment in (("forward", walking & (vx > 0.)), ("reverse", walking & (vx < 0.))):
                self.metrics[f"{name}_seconds"] += (segment & (wz == 0.)) * dt
                self.metrics[f"{name}_left_seconds"] += (segment & (wz > 0.)) * dt
                self.metrics[f"{name}_right_seconds"] += (segment & (wz < 0.)) * dt
        if FRESH_SUPPORT:
            vy = self.requested_velocity[:, 1]
            self.metrics["lateral_active_left"] += (self.command[:, 1] > 0) / steps
            self.metrics["lateral_active_right"] += (self.command[:, 1] < 0) / steps
            self.metrics["lateral_in_band"] += ((vy != 0) & (self.command[:, 1] == 0)) / steps
        self.metrics["error_vel_xy"] += (
            self.command[:, :2] - robot.root_link_lin_vel_b[:, :2]
        ).norm(dim=-1) / steps
        self.metrics["error_vel_yaw"] += (
            self.command[:, 2] - robot.root_link_ang_vel_b[:, 2]
        ).abs() / steps


class PlaybackVelocityCommand(TurnMixVelocityCommand):
    @property
    def requested_velocity(self):
        return self.vel_command_b


@dataclass(kw_only=True)
class TurnMixVelocityCommandCfg(UniformVelocityCommandCfg):
    rel_turn_envs: float = 0.0
    rel_lateral_envs: float = 0.0  # Among remaining non-standing, non-turn samples.
    # The task supplies the effective turn range explicitly.
    turn_wz_range: tuple[float, float] = (0.15, 0.30)
    training_deadband: tuple[float, float, float] | None = None  # m/s, m/s, rad/s

    def build(self, env: ManagerBasedRlEnv) -> TurnMixVelocityCommand:
        if self.training_deadband is not None:
            return DeadbandVelocityCommand(self, env)
        return PlaybackVelocityCommand(self, env)
