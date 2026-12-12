# Copyright 2026 Marc Duclusaud
# Modified for the M1_EDU flat-ground training task. M1_EDU-specific modifications: GPL-3.0-only.
#
# Licensed under the Apache License, Version 2.0.

"""Phase-free velocity tracking for the M1_EDU robot."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields
import math
from typing import Any

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ObjRef, RingPatternCfg, TerrainHeightSensorCfg,
    ContactMatch,
    ContactSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig
from rsl_rl.modules.distribution import GaussianDistribution

from mjlab_m1_edu.actuator.friction_dr_bam import randomize_bam_kp_friction
from mjlab_m1_edu.rl.symmetry import SYMMETRY_CFG
from mjlab_m1_edu.robot.m1_edu_constants import (
    ACTION_RANGE,
    ACTION_SCALE,
    CONTROLLED_ACTION_INDICES,
    CONTROLLED_JOINT_NAMES,
    FOOT_COLLISION_GEOMS,
    FOOT_CONTACT_CONDIM,
    FOOT_FRICTION_RANGE,
    FOOT_SITE_NAMES,
    FOOT_SOLE_SUPPORT_POINTS,
    FOOT_TORSIONAL_RANGE,
    HEAD_JOINT_EXPR,
    M1_EDU_ROBOT_CFG,
    POLICY_JOINT_EXPR,
    PSEUDO_INERTIA_ALPHA_RANGE,
    STEPS_PER_ENV,
    WALK_CMD_THRESHOLD,
)
from mjlab_m1_edu.tasks.actions import (
    DynamicShoulderJointPositionActionCfg,
    ShoulderBoundedMean,
)
from mjlab_m1_edu.tasks.mdp import (
    AE_HEADING_REPAIR, FLAT_COURSE, HIP_ARM_GROUP, HIP_GAIT, lateral_displacement_tracking,
    AE_PARENT,
    GAIT_RECIPE,
    E_WALK, FRESH_SUPPORT, LANDING_STOP, straight_path_tracking,
    RHOBAN_FOOT_REWARDS,
    TOTAL_UPDATES,
    SWING_ANKLE_TARGET_SPEED_RAD_S,
    MOTION_COST_WEIGHT,
    AIR_TIME_THRESHOLD_MAX,
    AIR_TIME_THRESHOLD_MIN,
    AIR_TIME_WEIGHT,
    FOOT_SWING_HEIGHT_WEIGHT,
    feet_swing_height,
    FEET_DISTANCE_DEADBAND,
    FEET_DISTANCE_TARGET,
    FEET_DISTANCE_WEIGHT,
    FOOT_TARGET_HEIGHT_M,
    MIN_VALID_SWING_TIME_S,
    PUSH_CURRICULUM_KEYFRAMES,
    PUSH_INTERVAL_S,
    UPRIGHT_ROLL_STD_RAD,
    UPRIGHT_STD_RAD,
    COMMAND_PROGRESS_WEIGHT,
    TurnMixVelocityCommandCfg,
    requested_velocity,
    normalized_motion_cost,
    recovery_balance_enabled,
    track_linear_velocity_with_recovery,
    track_angular_velocity_with_recovery,
    track_refinement_yaw,
    straight_heading_drift,
    ae_ground_spin, TURN_REFINEMENT, TURN_LOW_SPIN_RANGE,
    base_ang_vel_real_imu,
    feet_slip_with_recovery,
    expand_bam_friction_fields,
    feet_air_time,
    feet_clearance,
    rhoban_sole_clearance,
    feet_distance_penalty,
    fell_over_tilt,
    hold_joints_at_default,
    joint_pos_delayed,
    joint_vel_delayed,
    last_action_controlled,
    SHOULDER_SWING_AMPLITUDE,
    SHOULDER_SWING_FREQUENCY,
    SHOULDER_SWING_MOMENT_TAU_S,
    SHOULDER_SWING_CENTER,
    UPRIGHT_TILT_DEADBAND_RAD,
    SHOULDER_SWING_WEIGHT,
    no_stepping_penalty,
    pinned_curriculum,
    shoulder_swing_antiphase,
    push_curriculum,
    push_by_setting_velocity_with_recovery,
    push_velocity_range,
    sample_landing_motion,
    linear_track_std_for_iters,
    sigma_curriculum,
    speed_dependent_posture,
    upright as local_upright,
)

SCENE_CFG = SceneCfg(
    terrain=TerrainEntityCfg(
        terrain_type="plane",
        terrain_generator=None,
        max_init_terrain_level=0,
    ),
    num_envs=1,
    extent=2.0,
    entities={"robot": M1_EDU_ROBOT_CFG},
)

VIEWER_CONFIG = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name="base_link",
    distance=2.0,
    elevation=-15.0,
    azimuth=90.0,
)

SIM_CFG = SimulationCfg(
    mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=100,
    ),
    nconmax=80,
    njmax=512,
)


def make_m1_edu_velocity_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()
    balanced_recovery = recovery_balance_enabled()
    cfg.viewer = deepcopy(VIEWER_CONFIG)
    cfg.sim = deepcopy(SIM_CFG)
    cfg.scene = deepcopy(SCENE_CFG)

    feet_ground_sensor_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(left|right)_leg_ankle_roll_link$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    self_collision_sensor_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    cfg.scene.sensors = (
        feet_ground_sensor_cfg,
        self_collision_sensor_cfg,
    )

    # The actor has 18 slots; the actuator model limits target speed.
    old_joint_pos = cfg.actions["joint_pos"]
    assert not isinstance(old_joint_pos, DynamicShoulderJointPositionActionCfg)
    cfg.actions["joint_pos"] = DynamicShoulderJointPositionActionCfg(
        entity_name=old_joint_pos.entity_name,
        scale=dict(ACTION_SCALE),
        hip_phase_arm=bool(HIP_ARM_GROUP),
        actuator_names=POLICY_JOINT_EXPR,
        use_default_offset=old_joint_pos.use_default_offset,
        clip=old_joint_pos.clip,
        preserve_order=old_joint_pos.preserve_order,
        command_name="twist",
    )

    # Only the critic observes base linear velocity.
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]
    for _name in ("foot_height", "foot_air_time", "foot_contact", "foot_contact_forces"):
        cfg.observations["actor"].terms.pop(_name, None)
        cfg.observations["critic"].terms.pop(_name, None)

    for group in ("actor", "critic"):
        is_actor = group == "actor"
        cfg.observations[group].terms["joint_pos"] = ObservationTermCfg(
            # The actor reads delayed telemetry; the critic reads current state.
            func=joint_pos_delayed if is_actor else mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=POLICY_JOINT_EXPR),
                "biased": is_actor,
            },
            noise=Unoise(n_min=-0.001, n_max=0.001) if is_actor else None,
        )

    _jv_cfg = SceneEntityCfg("robot", joint_names=POLICY_JOINT_EXPR)
    cfg.observations["critic"].terms["joint_vel"] = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": _jv_cfg},
    )
    cfg.observations["actor"].terms["joint_vel"] = ObservationTermCfg(
        func=joint_vel_delayed,
        params={"asset_cfg": _jv_cfg},
        scale=1.0,
        clip=(-9.0, 9.0),                  # Clip observation outliers only.
        noise=Unoise(n_min=-0.10, n_max=0.10),
    )

    cfg.observations["actor"].terms["projected_gravity"] = deepcopy(
        cfg.observations["actor"].terms["projected_gravity"]
    )
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(
        n_min=-0.05, n_max=0.05
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )
    cfg.observations["actor"].terms["base_ang_vel"].func = base_ang_vel_real_imu
    cfg.observations["actor"].terms["projected_gravity"].params = {}
    cfg.observations["actor"].terms["base_ang_vel"].params = {}
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(
        n_min=-0.5, n_max=0.5  # Independent uniform gyro noise, rad/s per axis.
    )
    # The joint telemetry buffer supplies the delay for both position and velocity.
    # Disable manager-level delays to avoid delaying these signals twice.
    for _term in ("base_ang_vel", "projected_gravity"):
        _t = cfg.observations["actor"].terms[_term]
        _t.delay_min_lag = 0
        _t.delay_max_lag = 0
        _t.delay_update_period = 64
        _t.delay_per_env_phase = False
    for _term in ("joint_pos", "joint_vel"):
        _t = cfg.observations["actor"].terms[_term]
        _t.delay_min_lag = 0
        _t.delay_max_lag = 0
        _t.delay_update_period = 0
    if "base_ang_vel" in cfg.observations["critic"].terms:
        cfg.observations["critic"].terms["base_ang_vel"].func = base_ang_vel_real_imu
        cfg.observations["critic"].terms["base_ang_vel"].params = {}
    for group in ("actor", "critic"):
        cfg.observations[group].terms["actions"] = ObservationTermCfg(
            func=last_action_controlled, params={"feedback_mode": "raw"}
        )
    critic = cfg.observations["critic"]
    critic.enable_corruption = False
    for term in critic.terms.values():
        term.noise = None
    walking_threshold = WALK_CMD_THRESHOLD
    std_standing = {
        r".*hip_yaw.*": 0.1,
        r".*hip_roll.*": 0.1,
        r".*hip_pitch.*": 0.15,
        r".*knee.*": 0.15,
        r".*ankle_pitch.*": 0.1,
        r".*ankle_roll.*": 0.1,
        r".*shoulder_pitch.*": 0.10,
    }
    std_walking = {
        r".*hip_yaw.*": 0.2,
        r".*hip_roll.*": 0.2,
        r".*hip_pitch.*": 0.4,
        r".*knee.*": 0.4,
        r".*ankle_pitch.*": 0.3,
        r".*ankle_roll.*": 0.2,
        r".*shoulder_pitch.*": 0.4,
    }
    posture = RewardTermCfg(
        func=speed_dependent_posture,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=CONTROLLED_JOINT_NAMES
            ),
            "command_name": "twist",
            "std_standing": std_standing,
            "std_walking": std_walking,
            "std_running": std_walking,
            "walking_threshold": walking_threshold,
            "running_threshold": 1.5,
        },
    )

    foot_asset = SceneEntityCfg("robot", site_names=FOOT_SITE_NAMES, preserve_order=True)
    swing_params = {
        "sensor_name": feet_ground_sensor_cfg.name,
        "target_height": FOOT_TARGET_HEIGHT_M,
        "minimum_swing_time": MIN_VALID_SWING_TIME_S,
        "command_name": "twist",
        "command_threshold": walking_threshold,
        "asset_cfg": foot_asset,
        "support_points": FOOT_SOLE_SUPPORT_POINTS,
    }
    # Keep v253 log names, including the historical angular-momentum slot name.
    cfg.rewards = {
        "linear_velocity_tracking": RewardTermCfg(
            func=track_linear_velocity_with_recovery if balanced_recovery else mdp.track_linear_velocity, weight=2.0,
            params={"std": linear_track_std_for_iters(0), "command_name": "twist"},
        ),
        "angular_velocity_tracking": RewardTermCfg(
            func=track_angular_velocity_with_recovery if balanced_recovery else mdp.track_angular_velocity, weight=2.0,
            params={"std": math.sqrt(0.5), "command_name": "twist"},
        ),
        "gravity_uprightness": RewardTermCfg(
            func=local_upright, weight=1.0,
            params={
                "std": UPRIGHT_STD_RAD, "roll_std": UPRIGHT_ROLL_STD_RAD,
                "pitch": float(np.deg2rad(2.0)),
                "deadband": UPRIGHT_TILT_DEADBAND_RAD,
                "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
            },
        ),
        "speed_dependent_posture": posture,
        "base_roll_pitch_rate": RewardTermCfg(
            func=mdp.body_angular_velocity_penalty, weight=-0.05,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
        ),
        "shoulder_hip_antiphase": RewardTermCfg(
            func=mdp.angular_momentum_penalty, weight=-0.02,
            params={"sensor_name": "robot/root_angmom"},
        ),
        "joint_limit_violation": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
        "target_angle_smoothness": RewardTermCfg(
            func=normalized_motion_cost, weight=MOTION_COST_WEIGHT,
            params={"action_indices": CONTROLLED_ACTION_INDICES,
                    "command_name": "twist", "asset_cfg": SceneEntityCfg("robot"),
                    "request_curvature_scale": 1.0, "balanced_recovery": balanced_recovery,
                    "ankle_swing_target_speed": SWING_ANKLE_TARGET_SPEED_RAD_S},
        ),
        "feet_air_time_window": RewardTermCfg(
            func=feet_air_time, weight=AIR_TIME_WEIGHT,
            params={"sensor_name": feet_ground_sensor_cfg.name,
                    "threshold_min": AIR_TIME_THRESHOLD_MIN,
                    "threshold_max": AIR_TIME_THRESHOLD_MAX,
                    "command_name": "twist", "command_threshold": walking_threshold,
                    "include_turn": True},
        ),
        "speed_weighted_clearance_error": RewardTermCfg(
            func=feet_clearance, weight=-4.0, params=deepcopy(swing_params),
        ),
        "landing_peak_height_error": RewardTermCfg(
            func=feet_swing_height, weight=FOOT_SWING_HEIGHT_WEIGHT,
            params=deepcopy(swing_params),
        ),
        "stance_foot_slip": RewardTermCfg(
            func=feet_slip_with_recovery, weight=-1.0,
            params={"sensor_name": feet_ground_sensor_cfg.name,
                    "command_name": "twist", "command_threshold": walking_threshold,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITE_NAMES)},
        ),
        "self_contact": RewardTermCfg(
            func=mdp.self_collision_cost, weight=-1.0,
            params={"sensor_name": self_collision_sensor_cfg.name},
        ),
        "command_progress_and_standstill": RewardTermCfg(
            func=no_stepping_penalty, weight=COMMAND_PROGRESS_WEIGHT,
            params={"sensor_name": feet_ground_sensor_cfg.name,
                    "command_name": "twist", "command_threshold": walking_threshold,
                    "minimum_swing_time": MIN_VALID_SWING_TIME_S,
                    "asset_cfg": deepcopy(foot_asset)},
        ),
        "lateral_stance_width": RewardTermCfg(
            func=feet_distance_penalty, weight=FEET_DISTANCE_WEIGHT,
            params={"sensor_name": feet_ground_sensor_cfg.name,
                    "target_dist": FEET_DISTANCE_TARGET,
                    "deadband": FEET_DISTANCE_DEADBAND,
                    "command_name": "twist", "command_threshold": walking_threshold,
                    "asset_cfg": deepcopy(foot_asset)},
        ),
        "shoulder_swing_antiphase": RewardTermCfg(
            func=shoulder_swing_antiphase, weight=SHOULDER_SWING_WEIGHT,
            params={"command_name": "twist",
                    "amplitude": SHOULDER_SWING_AMPLITUDE,
                    "frequency": SHOULDER_SWING_FREQUENCY,
                    "moment_time_constant_s": SHOULDER_SWING_MOMENT_TAU_S,
                    "center_weight": SHOULDER_SWING_CENTER,
                    "asset_cfg": SceneEntityCfg("robot")},
        ),
    }
    if RHOBAN_FOOT_REWARDS:
        height_sensor = TerrainHeightSensorCfg(
            name="foot_height_scan",
            frame=tuple(ObjRef(type="site", name=site, entity="robot") for site in FOOT_SITE_NAMES),
            pattern=RingPatternCfg.single_ring(radius=.04, num_samples=2),
            ray_alignment="yaw", max_distance=1., exclude_parent_body=True,
            include_geom_groups=(0,), debug_vis=False,
        )
        cfg.scene.sensors += (height_sensor,)
        cfg.rewards["speed_weighted_clearance_error"] = RewardTermCfg(
            func=mdp.feet_clearance, weight=-2.,
            params=dict(height_sensor_name=height_sensor.name, asset_cfg=deepcopy(foot_asset),
                        target_height=.020, command_name="twist", command_threshold=.01),
        )
        cfg.rewards["landing_peak_height_error"].params["height_sensor_name"] = height_sensor.name
        cfg.rewards["stance_foot_slip"].func = mdp.feet_slip
        cfg.rewards["stance_foot_slip"].params["command_threshold"] = .01
        if E_WALK or GAIT_RECIPE == "rhoban_clearance":
            clearance = cfg.rewards["speed_weighted_clearance_error"]
            clearance.func = rhoban_sole_clearance
            clearance.params["sensor_name"] = feet_ground_sensor_cfg.name
    if HIP_GAIT:
        cfg.rewards["linear_velocity_tracking"].func = lateral_displacement_tracking
    if E_WALK or LANDING_STOP:
        cfg.rewards["angular_velocity_tracking"].func = straight_path_tracking
    if AE_PARENT is not None and not play:
        cfg.rewards["angular_velocity_tracking"].func = (
            straight_heading_drift if AE_HEADING_REPAIR else track_refinement_yaw
        )
    cfg.metrics["airborne_sole_down_speed"] = MetricsTermCfg(
        func=sample_landing_motion, per_substep=True,
    )

    _base_cmd: UniformVelocityCommandCfg = cfg.commands["twist"]
    command = TurnMixVelocityCommandCfg(
        **{f.name: getattr(_base_cmd, f.name) for f in fields(_base_cmd)}
    )
    cfg.commands["twist"] = command
    if FLAT_COURSE and not play:
        command.resampling_time_range = (6., 9.)
    if not play and (GAIT_RECIPE == "landing_stop" or FRESH_SUPPORT):
        command.training_deadband = (0.03, 0.03, 0.15 if (FRESH_SUPPORT or HIP_GAIT) and not FLAT_COURSE else 0.05)
        command.ranges.lin_vel_y = (-0.08, 0.08)
        command.rel_lateral_envs = 0.20
        for group in ("actor", "critic"):
            cfg.observations[group].terms["command"].func = requested_velocity
    else:
        command.ranges.lin_vel_y = (0.0, 0.0)
    command.rel_standing_envs = 0.20
    command.rel_turn_envs = 0.20
    command.turn_wz_range = (0.15 if (FRESH_SUPPORT or HIP_GAIT) and not FLAT_COURSE else 0.10, 0.35)
    command.rel_heading_envs = 0.0
    # The upstream forward-only sampler enforces a speed above the M1_EDU limit.
    command.rel_forward_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.ranges.lin_vel_x = (-0.20, 0.20)
    command.ranges.ang_vel_z = (-0.35, 0.35)
    command.viz.z_offset = 0.45

    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.01)
    # Nonzero curriculum pushes activate recovery.
    cfg.events["push_robot"].params["velocity_range"] = push_velocity_range(
        *PUSH_CURRICULUM_KEYFRAMES[0][1:]
    )
    cfg.events["push_robot"].func = push_by_setting_velocity_with_recovery
    cfg.events["push_robot"].interval_range_s = PUSH_INTERVAL_S
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_COLLISION_GEOMS
    cfg.events["foot_friction"].params["ranges"] = FOOT_FRICTION_RANGE
    # Randomize torsional friction separately from sliding friction.
    if FOOT_CONTACT_CONDIM >= 4:
        cfg.events["foot_friction_spin"] = EventTermCfg(
            mode="startup",
            func=ae_ground_spin if (AE_PARENT is not None or TURN_REFINEMENT) and not play else dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_COLLISION_GEOMS),
                "operation": "abs",
                "distribution": "log_uniform",
                "axes": [1],
                "ranges": FOOT_TORSIONAL_RANGE,
                "shared_random": True,
                **({"low_spin_range": TURN_LOW_SPIN_RANGE} if TURN_REFINEMENT and not play else {}),
            },
        )
    cfg.events["encoder_bias"].params["bias_range"] = (-0.025, 0.025)
    cfg.events["encoder_bias"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=POLICY_JOINT_EXPR
    )
    cfg.events["pseudo_inertia"] = EventTermCfg(
        mode="startup",
        func=dr.pseudo_inertia,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "alpha_range": PSEUDO_INERTIA_ALPHA_RANGE,
        },
    )
    cfg.events["bam_kp_friction"] = EventTermCfg(
        mode="startup", func=randomize_bam_kp_friction
    )
    # Randomize torso COM to model payload placement.
    com_range = (-0.010, 0.010) if (GAIT_RECIPE == "landing_stop" or FRESH_SUPPORT) else (-0.008, 0.008)
    cfg.events["base_com"].params["ranges"] = {
        0: com_range,
        1: com_range,
        2: com_range,
    }
    cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
    cfg.events["dof_armature_randomization"] = EventTermCfg(
        mode="startup",
        func=dr.joint_armature,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=POLICY_JOINT_EXPR),
            "operation": "scale",
            "ranges": (0.8, 1.2),
        },
    )
    cfg.events["hold_arms_head"] = EventTermCfg(
        mode="reset",
        func=hold_joints_at_default,
        params={
            # The action scale locks the fixed arm axes.
            "asset_cfg": SceneEntityCfg("robot", joint_names=HEAD_JOINT_EXPR),
        },
    )
    cfg.events["expand_bam_friction"] = EventTermCfg(
        mode="startup",
        func=expand_bam_friction_fields,
        params={},
    )
    if (GAIT_RECIPE == "landing_stop" or FRESH_SUPPORT):
        # pseudo_inertia writes body_ipos from the nominal model.
        cfg.events["base_com"] = cfg.events.pop("base_com")

    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=fell_over_tilt,
        params={
            "minimum_height": 0.15,
            "min_tilt": 1.0472,
            "open_iters": 3000,
        },
    )

    cfg.curriculum = {
        "push_curriculum": CurriculumTermCfg(
            func=push_curriculum, params={"label": "push", "term": "push_robot"},
        ),
        "sigma_curriculum": CurriculumTermCfg(
            func=sigma_curriculum, params={"term": "linear_velocity_tracking"},
        ),
    }

    # Evaluation freezes the terminal tracking kernel and disables random pushes.
    if play or pinned_curriculum():
        cfg.curriculum = {}
        cfg.rewards["target_angle_smoothness"].params["terminal_scale"] = True
        cfg.rewards["linear_velocity_tracking"].params["std"] = linear_track_std_for_iters(10**9)
        cfg.events["push_robot"].params["velocity_range"] = push_velocity_range(
            *(PUSH_CURRICULUM_KEYFRAMES[-1][1:] if not play else (0.0, 0.0, 0.0, 0.0))
        )
    if play:
        cfg.observations["actor"].enable_corruption = False

    return cfg


@dataclass
class _PpoWithSymmetry(RslRlPpoAlgorithmCfg):
    """Expose RSL-RL's symmetry option missing from the mjlab config."""

    symmetry_cfg: dict[str, Any] | None = None


# Exploration limits use raw action units before joint scaling.
_ACTION_STD_MAX = 0.35
_ACTION_STD_MIN = 0.12


class BoundedGaussianDistribution(GaussianDistribution):
    """Bound exploration noise in the unscaled action space."""

    def __init__(
        self,
        output_dim: int,
        init_std: float = 1.0,
        std_type: str = "scalar",
        std_max: float = _ACTION_STD_MAX,
        std_min: float = _ACTION_STD_MIN,
    ) -> None:
        super().__init__(output_dim, init_std=init_std, std_type=std_type)
        self.std_max = float(std_max)
        self.std_min = float(std_min)
        self.mean_transform = ShoulderBoundedMean(output_dim)

    def update(self, mlp_output: torch.Tensor) -> None:
        if self.std_type == "scalar":
            self.std_param.data.clamp_(min=self.std_min, max=self.std_max)
        else:
            self.log_std_param.data.clamp_(
                min=float(np.log(self.std_min)), max=float(np.log(self.std_max))
            )
        super().update(self.mean_transform(mlp_output))

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return self.mean_transform(mlp_output)

    def as_deterministic_output_module(self) -> torch.nn.Module:
        return deepcopy(self.mean_transform)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        # Historical checkpoints used identity means; preserve their inference.
        marker = prefix + "mean_transform.shoulder_mask"
        self.mean_transform = (
            ShoulderBoundedMean(self.output_dim).to(next(self.parameters()).device)
            if marker in state_dict else torch.nn.Identity()
        )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


M1_EDUVelocityRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "mjlab_m1_edu.tasks.m1_edu_velocity_env_cfg:BoundedGaussianDistribution",
            "init_std": _ACTION_STD_MAX,
            "std_type": "scalar",
            "std_max": _ACTION_STD_MAX,
            "std_min": _ACTION_STD_MIN,
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=_PpoWithSymmetry(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=deepcopy(SYMMETRY_CFG),
    ),
    wandb_project="m1_edu_velocity",
    experiment_name="m1_edu_velocity_json",
    clip_actions=ACTION_RANGE,
    logger="tensorboard",
    save_interval=20001,
    num_steps_per_env=STEPS_PER_ENV,
    max_iterations=15000,
)
