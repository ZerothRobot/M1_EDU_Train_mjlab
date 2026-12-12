"""Validate the M1_EDU reward recipe, 15000-update course and executable action contract."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import math
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from mjlab_m1_edu.actuator.friction_dr_bam import FrictionDRBamActuator
from mjlab_m1_edu.rl.obs_contract import POLICY_VERSION
from mjlab_m1_edu.robot.m1_edu_constants import ACTUATOR_JSON, robot_plant_contract
from mjlab_m1_edu.tasks import mdp
from mjlab_m1_edu.tasks.m1_edu_velocity_env_cfg import (
    make_m1_edu_velocity_env_cfg,
)

EXPECTED_WEIGHTS = {
    "linear_velocity_tracking": 2.0,
    "angular_velocity_tracking": 2.0,
    "gravity_uprightness": 1.0,
    "speed_dependent_posture": 1.0,
    "base_roll_pitch_rate": -0.05,
    "shoulder_hip_antiphase": -0.02,
    "joint_limit_violation": -1.0,
    "target_angle_smoothness": -1.0,
    "feet_air_time_window": 3.0,
    "speed_weighted_clearance_error": -4.0,
    "landing_peak_height_error": -0.25,
    "stance_foot_slip": -1.0,
    "self_contact": -1.0,
    "command_progress_and_standstill": -1.0,
    "lateral_stance_width": -200.0,
    "shoulder_swing_antiphase": -0.5,
}


def check_configuration():
    cfg = make_m1_edu_velocity_env_cfg()
    expected = EXPECTED_WEIGHTS.copy()
    if mdp.RHOBAN_FOOT_REWARDS:
        expected["speed_weighted_clearance_error"] = -2.0
    assert {k: v.weight for k, v in cfg.rewards.items()} == expected
    for reward in cfg.rewards.values():
        if inspect.isfunction(reward.func):
            inspect.signature(reward.func).bind(None, **reward.params)
    action = cfg.actions["joint_pos"]
    assert math.isclose(action.shoulder_action_scale, 0.18)
    assert math.isclose(
        cfg.rewards["shoulder_swing_antiphase"].params["amplitude"], 0.12
    )
    assert action.scale[r".*shoulder_pitch.*"] == action.shoulder_action_scale
    assert not action.shoulder_command_gate
    assert not action.shoulder_motion_gate and action.shoulder_stop_rate == 0
    assert (mdp.AIR_TIME_THRESHOLD_MIN, mdp.AIR_TIME_THRESHOLD_MAX) == (0.125, 0.300)
    assert (mdp.REQUEST_SPEED_COST, mdp.TARGET_ACCEL_COST, mdp.ACTUAL_SPEED_COST) == (
        0.05,
        0.02,
        2.0,
    )
    params = cfg.rewards["target_angle_smoothness"].params
    assert (
        "moving_request_curvature" not in params
        and "standing_curvature_increment" not in params
    )
    assert params["request_curvature_scale"] == 1.0
    assert (
        params["ankle_swing_target_speed"] == mdp.SWING_ANKLE_TARGET_SPEED_RAD_S == 4.0
    )
    assert math.isclose(
        cfg.rewards["angular_velocity_tracking"].params["std"], math.sqrt(0.5)
    )
    assert mdp.linear_track_std_for_iters(mdp.TOTAL_UPDATES) < 0.12
    assert mdp.FOOT_TARGET_HEIGHT_M == 0.022 and math.isclose(
        mdp.FEET_DISTANCE_TARGET + mdp.FEET_DISTANCE_DEADBAND, 0.086
    )
    assert not mdp.recovery_balance_enabled()
    assert "sequence_repair" not in cfg.rewards["feet_air_time_window"].params
    assert (
        "sequence_repair" not in cfg.rewards["command_progress_and_standstill"].params
    )
    assert cfg.commands["twist"].turn_wz_range == (
        0.15 if (mdp.FRESH_SUPPORT or mdp.HIP_GAIT) and not mdp.FLAT_COURSE else 0.10,
        0.35,
    )
    yaw_name = (
        "track_refinement_yaw"
        if mdp.AE_PARENT is not None
        else "track_angular_velocity"
    )
    if mdp.E_WALK or mdp.LANDING_STOP:
        yaw_name = "straight_path_tracking"
    if mdp.AE_HEADING_REPAIR:
        yaw_name = "straight_heading_drift"
    assert cfg.rewards["angular_velocity_tracking"].func.__name__ == yaw_name
    critic = cfg.observations["critic"]
    actor = cfg.observations["actor"]
    assert "foot_state" not in critic.terms
    assert not critic.enable_corruption
    assert all(term.noise is None and term.delay_min_lag == term.delay_max_lag == 0
               for term in critic.terms.values())
    assert critic.terms["joint_pos"].params["biased"] is False
    assert actor.enable_corruption and actor.terms["joint_pos"].params["biased"]
    assert actor.terms["base_ang_vel"].noise.n_max == 0.5
    actuator, = cfg.scene.entities["robot"].articulation.actuators
    assert Path(actuator.json_path) == ACTUATOR_JSON
    assert actuator.target_names_expr == (r".*_joint$",) and actuator.kp_fw > 0
    assert robot_plant_contract()["actuator_json_sha256"] == hashlib.sha256(
        ACTUATOR_JSON.read_bytes()
    ).hexdigest()
    assert cfg.events["encoder_bias"].params["bias_range"] == (-0.025, 0.025)
    armature = cfg.events["dof_armature_randomization"]
    assert armature.params["operation"] == "scale"
    assert armature.params["ranges"] == (0.8, 1.2)
    assert not cfg.events["bam_kp_friction"].params
    schedule = mdp.gait_schedule(14000)
    assert "sequence" not in schedule
    assert schedule["shoulder_speed"] == 3.0
    assert schedule["shoulder_accel"] == 30.0
    assert mdp.QUALITY_PROGRESS_MIN == 0.70 and mdp.MOTION_READY_ITERATIONS == 100
    assert cfg.decimation * cfg.sim.mujoco.timestep == 0.02
    return cfg


def check_environment(device, steps):
    cfg = check_configuration()
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        actuator, = env.scene["robot"].actuators
        assert isinstance(actuator, FrictionDRBamActuator)
        assert actuator.cfg.kp_fw == cfg.scene.entities["robot"].articulation.actuators[0].kp_fw
        assert torch.all((actuator.kp_scale >= 0.85) & (actuator.kp_scale <= 1.15))
        assert torch.all((actuator.friction_scale >= 0.80) & (actuator.friction_scale <= 1.30))
        obs, _ = env.reset()
        assert obs["actor"].shape == (2, 63) and obs["critic"].shape == (2, 66)
        for _ in range(steps):
            obs, reward, *_ = env.step(torch.randn(2, 18, device=device) * 0.1)
            assert (
                all(torch.isfinite(x).all() for x in obs.values())
                and torch.isfinite(reward).all()
            )
        print("Environment OK: actor63 critic66, 16 rewards, finite steps", flush=True)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-only", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=8)
    a = p.parse_args()
    if a.config_only:
        check_configuration()
    else:
        check_environment(a.device, a.steps)
    print(
        f"{POLICY_VERSION} base contract OK; behavioral and hardware acceptance still required"
    )


if __name__ == "__main__":
    main()
