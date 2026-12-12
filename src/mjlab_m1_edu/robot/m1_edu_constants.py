"""M1_EDU robot assets and actuator configuration."""

import hashlib
import os
from pathlib import Path

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from mjlab_m1_edu.actuator.friction_dr_bam import (
    FrictionDRBamActuatorCfg,
    backlash_from_json,
    firmware_kp_vector,
)
from mjlab_m1_edu.actuator.packet_loss import COMMAND_PACKET_LOSS

_ROBOT_DIR = Path(__file__).parent / "M1_EDU"
ROBOT_VARIANT = "standard"
M1_EDU_XML = _ROBOT_DIR / "M1_EDU.xml"
ACTUATOR_JSON = _ROBOT_DIR.parent / "params" / "sts3215_m6.json"
# Exact file revisions on either side of the root model-label rename.
_XML_LABEL_RENAME = (
    "cbb5ef0a97975d1dac56d4ab72d6e19a9e6408bc2e238562475d02132efe1acb",
    "daa9e87215602a75c2a1d92e3ad7c074a87b91c6991825e6402e5c74eace800b",
)
DEFAULT_ACTUATOR_KP = 20.0
FIRMWARE_KP = float(os.environ.get("M1_EDU_KP", DEFAULT_ACTUATOR_KP))


def firmware_kp_for_joints(names) -> tuple[float, ...]:
    return firmware_kp_vector(names, FIRMWARE_KP, {})


def robot_plant_contract(kp: float | None = None) -> dict:
    """Portable identity and fit-field semantics for manifests and checkpoints."""
    return {
        "variant": ROBOT_VARIANT,
        "model_xml": M1_EDU_XML.name,
        "model_xml_sha256": hashlib.sha256(M1_EDU_XML.read_bytes()).hexdigest(),
        "actuator_json": ACTUATOR_JSON.name,
        "actuator_json_sha256": hashlib.sha256(ACTUATOR_JSON.read_bytes()).hexdigest(),
        "actuator_behavior_version": 2,
        "firmware_kp": {"default": FIRMWARE_KP if kp is None else kp, "overrides": {}},
        "command_delay": "json_field_unused; existing_actuator_delay_buffer",
        "q_offset": "fit_field_unused_in_whole_robot_control",
        "backlash": "json_field_used_by_project_backlash_model",
    }


def validate_robot_plant(saved: dict | None, current: dict | None = None) -> None:
    """Require matching plant assets for M1_EDU checkpoint resume and playback."""
    current = robot_plant_contract() if current is None else current
    if isinstance(saved, dict) and (
        saved.get("model_xml_sha256"), current.get("model_xml_sha256")
    ) == _XML_LABEL_RENAME:
        saved = {**saved, "model_xml_sha256": current["model_xml_sha256"]}
    keys = ("variant", "model_xml_sha256", "actuator_json_sha256")
    # Checkpoints predating the wheel were trained with behavior version 1.
    if (
        not isinstance(saved, dict)
        or any(saved.get(k) != current.get(k) for k in keys)
        or saved.get("actuator_behavior_version", 1) != current.get("actuator_behavior_version", 1)
    ):
        expected = saved.get("variant", "unknown") if isinstance(saved, dict) else "missing"
        raise ValueError(
            f"Robot plant mismatch: checkpoint={expected}, selected={current['variant']}. "
            "Use the checkpoint's matching XML and actuator model/JSON. "
            "Legacy wheel checkpoints require the original wheel-based checkout."
        )
    # The released reference and early training checkpoints used a fixed gain.
    legacy_gain = {"default": 20.0, "overrides": {}}
    saved_gain = saved.get("firmware_kp", legacy_gain)
    current_gain = current.get("firmware_kp", legacy_gain)
    if saved_gain != current_gain:
        raise ValueError(f"M1_EDU actuator Kp mismatch: checkpoint={saved_gain}, configured={current_gain}. "
                         "Set M1_EDU_KP to the checkpoint's nominal gain for playback or resume.")

# The bent-knee HOME pose is encoded in XML link quaternions at qpos=0.
M1_EDU_STAND_Z = 0.2565
# Shared nonzero-command threshold for posture and stepping rewards.
WALK_CMD_THRESHOLD = 0.0
# Environment steps per PPO rollout; also used by curriculum scheduling.
STEPS_PER_ENV = 24
# Speed reporting references in rad/s; these do not clip joint velocity.
# The JSON target rate and physical load jointly determine actuator motion.
SERVO_WARN_DQ = 3.5
SERVO_LIMIT_DQ = 5.5
# Scale mass and inertia together over approximately 0.90-1.10.
PSEUDO_INERTIA_ALPHA_RANGE = (-0.0527, 0.0477)
HIP_GAIT_GROUPS = ("hip_gait", "hip_gait_ankle")
FRESH_SUPPORT_RECIPES = ("landing_stop_b", "landing_stop_b_turn")
LANDING_RECIPES = ("landing_stop", "landing_stop_reverse_x", *FRESH_SUPPORT_RECIPES)
FOOT_FRICTION_RANGE = (0.25, 0.95)
FOOT_SLIDING_FRICTION = 0.75
FOOT_CONTACT_CONDIM = 4
FOOT_TORSIONAL_FRICTION = 0.007
FOOT_ROLLING_FRICTION = 0.001
FOOT_TORSIONAL_RANGE = (0.0015, 0.014)
# Forward and yaw command limits shared by training and playback.
WALK_VX_RANGE = 0.20
WALK_YAW_RANGE = 0.35

# Free band below nominal height before the walking crouch penalty, in meters.
STAND_Z_FREE_BAND = 0.002

# Raw action clip range shared by training and playback.
ACTION_RANGE = 4.0

# Target-angle displacement in radians per raw policy action.

LEGACY_HIP_YAW_ACTION_SCALE = 0.12
ACTION_SCALE: dict[str, float] = {
    r".*hip_yaw.*": 0.15 if ROBOT_VARIANT == "standard" else LEGACY_HIP_YAW_ACTION_SCALE,
    r".*hip_roll.*": 0.10,
    r".*hip_pitch.*": 0.26,
    r".*knee.*": 0.26,
    r".*ankle_pitch.*": 0.24,
    r".*ankle_roll.*": 0.14,
    # Keep eighteen action slots; zero shoulder-roll/elbow scales leave fourteen active joints.
    r".*shoulder_pitch.*": 0.18,
    r".*shoulder_roll.*": 0.0,
    r".*elbow.*": 0.0,
}

# New-training/no-checkpoint authority; archived models use their own saved scale.
SHOULDER_PITCH_ACTION_SCALE = ACTION_SCALE[r".*shoulder_pitch.*"]
# Missing-metadata gate/return defaults; new courses serialize explicit settings.
SHOULDER_PITCH_FULL_SPEED = 0.20
SHOULDER_STOP_RATE = (
    0.0  # Use the archived direct return, with the shared target guard.
)

# Target-increment limit shared by training, native playback and deployment.
# 0.11 rad per 20 ms corresponds to a target rate of 5.5 rad/s.


ACTION_MAX_DELTA_RAD = 0.11
SHOULDER_PITCH_ACTION_INDICES = (12, 15)

LEG_JOINT_NAMES: tuple[str, ...] = (
    "left_leg_hip_yaw_joint",
    "left_leg_hip_roll_joint",
    "left_leg_hip_pitch_joint",
    "left_leg_knee_pitch_joint",
    "left_leg_ankle_pitch_joint",
    "left_leg_ankle_roll_joint",
    "right_leg_hip_yaw_joint",
    "right_leg_hip_roll_joint",
    "right_leg_hip_pitch_joint",
    "right_leg_knee_pitch_joint",
    "right_leg_ankle_pitch_joint",
    "right_leg_ankle_roll_joint",
)


POLICY_JOINT_NAMES: tuple[str, ...] = LEG_JOINT_NAMES + (
    "left_arm_shoulder_pitch_joint",
    "left_arm_shoulder_roll_joint",
    "left_arm_elbow_roll_joint",
    "right_arm_shoulder_pitch_joint",
    "right_arm_shoulder_roll_joint",
    "right_arm_elbow_roll_joint",
)

HIP_YAW_ACTION_INDICES = tuple(i for i, name in enumerate(POLICY_JOINT_NAMES) if "hip_yaw" in name)


def action_scale_vector() -> tuple[float, ...]:
    """Return action scales in POLICY_JOINT_NAMES order: twelve legs and six arms."""
    import re

    out: list[float] = []
    for name in POLICY_JOINT_NAMES:
        matched: float | None = None
        for pat, val in ACTION_SCALE.items():
            if re.search(pat, name):
                matched = val
                break
        if matched is None:
            raise KeyError(f"no action scale for {name}")
        out.append(matched)
    return tuple(out)


CONTROLLED_ACTION_INDICES: tuple[int, ...] = tuple(
    index for index, scale in enumerate(action_scale_vector()) if scale > 0.0
)
NON_EXECUTABLE_ACTION_INDICES: tuple[int, ...] = tuple(
    index
    for index in range(len(POLICY_JOINT_NAMES))
    if index not in CONTROLLED_ACTION_INDICES
)
CONTROLLED_JOINT_NAMES: tuple[str, ...] = tuple(
    POLICY_JOINT_NAMES[index] for index in CONTROLLED_ACTION_INDICES
)


# Exclude head joints and retain the twelve leg and six arm policy slots.
POLICY_JOINT_EXPR: tuple[str, ...] = (r"^(?!head_).*_joint$",)
HEAD_JOINT_EXPR: tuple[str, ...] = (r"^head_.*",)

FOOT_COLLISION_GEOMS: tuple[str, ...] = (
    "left_leg_ankle_roll_link_collision",
    "right_leg_ankle_roll_link_collision",
)
FOOT_SITE_NAMES: tuple[str, ...] = ("left_foot", "right_foot")

# Twelve sole support points approximate minimum mesh height within 0.8 mm over the tested tilt range.

# Mirror local y for the right foot instead of duplicating the geometry.
_LEFT_FOOT_SOLE_SUPPORT_POINTS: tuple[tuple[float, float, float], ...] = (
    (-0.03511426, -0.03069704, -0.00000192),
    (-0.04512293, -0.02249806, 0.00090686),
    (0.04512143, -0.00749807, 0.00092216),
    (-0.03500074, -0.03262024, 0.00089654),
    (-0.03500074, 0.03262410, 0.00096304),
    (0.03101808, 0.02807933, 0.00005818),
    (0.02812639, -0.02919652, -0.00000021),
    (-0.04462751, 0.02562984, 0.00095591),
    (0.04318641, 0.01717042, 0.00094731),
    (0.04083812, -0.02152894, 0.00090786),
    (-0.04318976, -0.02844773, 0.00090079),
    (-0.04057282, 0.02884301, 0.00005876),
)
FOOT_SOLE_SUPPORT_POINTS = (
    _LEFT_FOOT_SOLE_SUPPORT_POINTS,
    tuple((x, -y, z) for x, y, z in _LEFT_FOOT_SOLE_SUPPORT_POINTS),
)


def sole_clearance_numpy(center_z: float, rotation, foot_index: int) -> float:
    """Compute minimum sole support-point height in world coordinates."""
    import numpy as np

    support = np.asarray(FOOT_SOLE_SUPPORT_POINTS[foot_index], dtype=np.float64)
    return float(center_z + (support @ np.asarray(rotation).reshape(3, 3)[2]).min())


_FOOT_SITE_POS = {
    "left_leg_ankle_roll_link": (0.00737, 0.01907, -0.03241),
    "right_leg_ankle_roll_link": (0.00737, -0.01906, -0.03243),
}


def _delete_named(spec: mujoco.MjSpec, getter, names: tuple[str, ...]) -> None:
    for name in names:
        element = getter(name)
        if element is not None:
            spec.delete(element)


def _prepare_m1_edu_spec(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Remove the scene floor, add sensor sites and replace XML actuator definitions."""
    spec.modelname = "M1_EDU"
    for pair in list(spec.pairs):
        spec.delete(pair)
    _delete_named(spec, spec.geom, ("floor",))
    _delete_named(spec, spec.light, ("light1", "light2"))

    spec.body("base_link").pos = [0.0, 0.0, 0.0]

    imu_body = spec.body("imu_Link")
    imu_site = imu_body.add_site()
    imu_site.name = "imu"
    imu_site.pos = [0.0, 0.0, 0.0]
    imu_site.group = 3

    for body_name, pos in _FOOT_SITE_POS.items():
        site = spec.body(body_name).add_site()
        side = "left" if body_name.startswith("left_") else "right"
        site.name = f"{side}_foot"
        site.pos = list(pos)
        site.group = 3

    def _add_site_sensor(name: str, sensor_type: int) -> None:
        s = spec.add_sensor()
        s.name = name
        s.type = sensor_type
        s.objtype = mujoco.mjtObj.mjOBJ_SITE
        s.objname = "imu"

    _add_site_sensor("orientation", mujoco.mjtSensor.mjSENS_FRAMEQUAT)
    spec.sensor("orientation").noise = 0.001
    _add_site_sensor("angular-velocity", mujoco.mjtSensor.mjSENS_GYRO)
    spec.sensor("angular-velocity").noise = 0.005
    _add_site_sensor("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO)
    _add_site_sensor("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER)
    _add_site_sensor("imu_accel", mujoco.mjtSensor.mjSENS_ACCELEROMETER)

    angmom = spec.add_sensor()
    angmom.name = "root_angmom"
    angmom.type = mujoco.mjtSensor.mjSENS_SUBTREEANGMOM
    angmom.objtype = mujoco.mjtObj.mjOBJ_BODY
    angmom.objname = "base_link"

    for act in list(spec.actuators):
        spec.delete(act)

    return spec


def get_m1_edu_spec() -> mujoco.MjSpec:
    return _prepare_m1_edu_spec(mujoco.MjSpec.from_file(str(M1_EDU_XML)))


HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, M1_EDU_STAND_Z),
    joint_pos={".*": 0.0},
    joint_vel={".*": 0.0},
)

_FOOT_GEOM_RE = r"^(left|right)_leg_ankle_roll_link_collision$"
FULL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={
        _FOOT_GEOM_RE: FOOT_CONTACT_CONDIM,
        ".*_collision": 1,
    },
    priority={_FOOT_GEOM_RE: 1},
    # Friction order: sliding, torsional, rolling; condim=3 ignores the last two.
    friction={_FOOT_GEOM_RE: (FOOT_SLIDING_FRICTION, FOOT_TORSIONAL_FRICTION, FOOT_ROLLING_FRICTION)},
)

actuators = FrictionDRBamActuatorCfg(
    json_path=str(ACTUATOR_JSON),
    target_names_expr=(r".*_joint$",),
    kp_fw=FIRMWARE_KP,
    vin=12.0,
    vin_range=(10.0, 12.4),
    vin_drop_resistance_range=(0.0, 0.2),
    vin_min=10.0,
    delay_min_lag=1,
    delay_max_lag=3,
    backlash=backlash_from_json(ACTUATOR_JSON),
    max_current=3.25,
    command_packets=COMMAND_PACKET_LOSS,
)

M1_EDU_ROBOT_CFG = EntityCfg(
    spec_fn=get_m1_edu_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)
