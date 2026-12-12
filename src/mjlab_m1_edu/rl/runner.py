"""PPO runner with checkpointed curriculum state and compact console logging."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import torch
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.rl.exporter_utils import attach_metadata_to_onnx

from mjlab_m1_edu.rl.obs_contract import (
    M1_EDUCheckpointKey as Key,
    POLICY_VERSION,
    checkpoint_feedback,
    checkpoint_infos,
    policy_metadata,
    set_env_feedback,
)
from mjlab_m1_edu.robot.m1_edu_constants import (
    LEGACY_HIP_YAW_ACTION_SCALE,
    FOOT_SLIDING_FRICTION, FOOT_TORSIONAL_FRICTION, robot_plant_contract, validate_robot_plant,
)
from mjlab_m1_edu.tasks import mdp

_MOTION_STATE_FIELDS = (
    "motion_scale", "quality_iteration", "quality_ema", "ready_iterations",
    "ramp_iterations", "quality_ready", "quality_unlocked",
)
# Filter console output while preserving full backend metrics.
_CORE_EXTRAS = (
    "Metrics/air_time_mean",
    "Metrics/peak_height_mean",
    "Metrics/sole_peak_height_mean",
    "Metrics/sole_clearance_deficit",
    "Metrics/landing_down_speed_mean",
    "Metrics/descent_xy_cost_per_event",
    "Metrics/straight_heading_rate_abs",
    "Metrics/straight_oscillation_rate_abs",
    "Metrics/arm_phase_eligible",
    "Metrics/arm_phase_error_deg",
    "Metrics/slip_velocity_mean",
    "Metrics/action_delta_rms",
    "Metrics/joint_speed_over_frac_normal",
    "Metrics/arm_swing_rms_rad",
    "Metrics/arm_target_rms_rad",
    "Metrics/arm_phase_target_half_range_deg",
    "Metrics/arm_wrong_phase_cost",
    "Metrics/arm_cycle_forward_deg",
    "Metrics/arm_cycle_backward_deg",
    "Metrics/arm_cycles_completed",
    "Metrics/turn_same_foot_repeat_fraction",
    "Metrics/turn_alternation_paid",
    "Metrics/turn_long_same_foot_fraction",
    "Metrics/recovery_active_frac",
    "Metrics/standing_settling_cost",
    "Episode_Reward/linear_velocity_tracking",
    "Episode_Reward/angular_velocity_tracking",
    "Episode_Termination/fell_over",
)


_DROP_LINE_PREFIXES = (
    "Run name:",
    "Time elapsed:",
    "Total steps:",
    "Collection time:",
    "Learning time:",
    "Mean value loss:",
    "Mean surrogate loss:",
    "Mean entropy loss:",
    "Mean symmetry loss:",
)


def _print_filtered(text: str, log_file=None) -> None:
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or set(stripped) in ({"#"}, {"-"}):
            continue
        if stripped.startswith(_DROP_LINE_PREFIXES):
            continue
        if stripped.startswith(("Metrics/", "Episode_Reward/", "Episode_Termination/", "Curriculum/")):
            if stripped.partition(":")[0] not in _CORE_EXTRAS:
                continue
        kept.append(line)
    if kept:
        report = "\n".join(kept)
        print(report)
        if log_file is not None:
            print(re.sub(r"\x1b\[[0-9;]*m", "", report), file=log_file, flush=True)


class M1_EDUOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu") -> None:
        super().__init__(env, train_cfg, log_dir, device)
        self.initialization = {"type": "random_weights", "parent_checkpoint": None}
        actuator, = env.unwrapped.scene["robot"].actuators
        self.robot_plant = robot_plant_contract(kp=actuator.cfg.kp_fw)
        self.refinement_start_lr: float | None = None
        print(f"[M1_EDU] recipe={mdp.GAIT_RECIPE} rank={self.gpu_global_rank}/{self.gpu_world_size} envs={env.unwrapped.num_envs}", flush=True)
        self._gait_schedule()

    def _gait_schedule(self) -> None:
        env = self.env.unwrapped
        schedule = mdp.gait_schedule(mdp.curriculum_iters(env))
        action = env.action_manager.get_term("joint_pos")
        action.set_shoulder_scale(schedule["shoulder_scale"])
        arm = env.reward_manager.get_term_cfg("shoulder_swing_antiphase")
        arm.params["amplitude"] = schedule["amplitude"]
        arm.func.amplitude = arm.params["amplitude"]
        motion = env.reward_manager.get_term_cfg("target_angle_smoothness").func
        cols = list(motion.shoulder_speed_columns)
        motion.speed_limits[cols] = schedule["shoulder_speed"]
        motion.request_speed_limits[cols] = schedule["shoulder_speed"]
        motion.accel_reference[cols] = schedule["shoulder_accel"]

    def _feedback_mode(self) -> str:
        return self.env.unwrapped.observation_manager.get_term_cfg(
            "actor", "actions"
        ).params["feedback_mode"]

    def _arm_training_config(self) -> dict:
        env = self.env.unwrapped
        return {
            "action_scale": float(env.action_manager.get_term("joint_pos").cfg.shoulder_action_scale),
            "swing_amplitude": float(env.reward_manager.get_term_cfg("shoulder_swing_antiphase").params["amplitude"]),
        }

    def _exploration_schedule(self, iteration: int) -> None:
        if iteration >= mdp.FOUNDATION_UPDATES:
            progress = mdp.refinement_progress(iteration)
            if self.refinement_start_lr is None:
                self.refinement_start_lr = min(self.alg.learning_rate, 1e-4)
            final_lr = min(self.refinement_start_lr, 5e-5)
            self.alg.learning_rate = self.refinement_start_lr + progress * (final_lr - self.refinement_start_lr)
            self.alg.schedule = "fixed"
            self.alg.clip_param = .2 - .1 * progress
            self.alg.entropy_coef = .0044 - .0014 * progress
            distribution = self.alg.get_policy().distribution
            distribution.std_min = .057 - .007 * progress
            distribution.std_max = .35 - .235 * mdp.course_ramp(iteration, mdp.FOUNDATION_UPDATES, 14500)
            for group in self.alg.optimizer.param_groups:
                group["lr"] = self.alg.learning_rate
            return
        fraction = 0.7 * mdp.course_ramp(iteration, 4000, mdp.FOUNDATION_UPDATES)
        self.alg.get_policy().distribution.std_min = 0.12 - 0.09 * fraction
        self.alg.entropy_coef = 0.01 - 0.008 * fraction

    def save(self, path: str, infos=None) -> None:
        env = self.env.unwrapped
        motion = env.reward_manager.get_term_cfg("target_angle_smoothness").func
        action = env.action_manager.get_term("joint_pos")
        infos = {
            **(infos or {}),
            **policy_metadata(self._feedback_mode()),
            Key.FRESH_GAIT_RECIPE: mdp.GAIT_RECIPE,
            Key.ROBOT_PLANT: self.robot_plant,
            Key.ENVIRONMENT_STEPS: int(env.common_step_counter),
            Key.TRAINING_LAYOUT: {
                "num_envs_per_rank": env.num_envs,
                "world_size": getattr(self, "gpu_world_size", 1),
            },
            Key.ACTION_FEEDBACK_MASK: list(mdp.ACTION_FEEDBACK_MASK),
            Key.ARM_TRAINING: self._arm_training_config(),
            Key.GAIT_SCHEDULE: mdp.gait_schedule(mdp.curriculum_iters(env)),
            Key.HEADING_FEEDBACK: {"trained_fraction_of_straight": 0., "default_enabled": False},
            Key.ACTION_CONFIG: {
                "hip_yaw_action_scale": action.cfg.scale[r".*hip_yaw.*"],
                "shoulder_action_scale": float(action.cfg.shoulder_action_scale),
                "shoulder_full_speed": float(action.cfg.shoulder_full_speed),
                "shoulder_stop_rate": float(action.cfg.shoulder_stop_rate),
                "hip_phase_arm_deg": action.hip_arm_limit_deg() if mdp.HIP_ARM_GROUP else 0.,
                "shoulder_command_gate": False,
                "shoulder_motion_gate": False,
            },
            Key.COMMAND_LIMITS: {
                "max_cmd_vx": 0.2,
                "max_cmd_vy": max(env.command_manager.get_term("twist").cfg.ranges.lin_vel_y),
                "max_cmd_wz": 0.35,
            },
            Key.INITIALIZATION: self.initialization,
            Key.TRAINING_STATE: {
                "refinement_start_lr": self.refinement_start_lr,
                "motion": {key: getattr(motion, key) for key in _MOTION_STATE_FIELDS},
                "quality_totals": motion.quality_totals.detach().cpu(),
                "algorithm": {"learning_rate": self.alg.learning_rate, "schedule": self.alg.schedule},
            },
        }
        if mdp.FLAT_COURSE:
            infos[Key.FLAT_COURSE] = mdp.FLAT_COURSE
        if mdp.HIP_ARM_GROUP:
            infos[Key.HIP_ARM_GROUP] = mdp.HIP_ARM_GROUP
        if mdp.LANDING_STOP:
            infos[Key.NOMINAL_FOOT_CONTACT] = [FOOT_SLIDING_FRICTION, FOOT_TORSIONAL_FRICTION]
        super().save(path, infos)

    def load(self, path: str, load_cfg=None, strict: bool = True, map_location=None) -> dict:
        state = torch.load(path, map_location="cpu", weights_only=False)
        infos = checkpoint_infos(state)
        validate_robot_plant(infos.get(Key.ROBOT_PLANT), self.robot_plant)
        mode = checkpoint_feedback(state)
        # Inference may load historical models; PPO cannot resume across different
        # feedback semantics, even with identical input dimensions.
        training_load = load_cfg is None or any(
            load_cfg.get(key, False) for key in ("optimizer", "critic", "iteration")
        )
        if training_load and infos.get(Key.PLAYBACK_ONLY):
            raise ValueError("This M1_EDU checkpoint is for playback only and cannot resume PPO training.")
        if training_load and mode != self._feedback_mode():
            raise ValueError("Action feedback contract changed; start a fresh training run.")
        if training_load and infos.get(Key.POLICY_VERSION) != POLICY_VERSION:
            raise ValueError("Reward recipe changed; start a fresh training run.")
        if training_load and Key.LANDING_XYZ_START_ITERATION in infos:
            raise ValueError("The retired XYZ landing checkpoint supports playback only in this checkout.")
        if training_load and infos.get(Key.FRESH_GAIT_RECIPE) != mdp.GAIT_RECIPE:
            raise ValueError("Training recipe differs from the checkpoint.")
        if training_load:
            if infos.get(Key.FLAT_SLOW_STRAIGHTS):
                raise ValueError("This checkpoint used retired slow straight sampling and supports playback only.")
            if infos.get(Key.FLAT_COURSE, "") != mdp.FLAT_COURSE:
                raise ValueError("Flat course differs from the training checkpoint.")
            if mdp.FLAT_COURSE and (
                not state.get("optimizer_state_dict") or not infos.get(Key.TRAINING_STATE)
                or infos.get(Key.ENVIRONMENT_STEPS) != (state["iter"] + 1) * mdp.STEPS_PER_ITERATION
            ):
                raise ValueError("Flat continuation requires a completed update and saved PPO training state.")
            saved_group = infos.get(Key.HIP_ARM_GROUP, "")
            if saved_group and saved_group != mdp.HIP_ARM_GROUP:
                raise ValueError("Hip gait group differs from the training checkpoint.")
            layout = infos.get(Key.TRAINING_LAYOUT)
            expected = {"num_envs_per_rank": self.env.unwrapped.num_envs,
                        "world_size": getattr(self, "gpu_world_size", 1)}
            if layout != expected:
                raise ValueError(f"Exact resume requires the saved training layout: {layout}, got {expected}")
        set_env_feedback(self.env.unwrapped, mode)
        super().load(path, load_cfg, strict, map_location)
        action = self.env.unwrapped.action_manager.get_term("joint_pos")
        action_config = infos.get(Key.ACTION_CONFIG, {})
        action.set_hip_yaw_scale(action_config.get("hip_yaw_action_scale", LEGACY_HIP_YAW_ACTION_SCALE))
        if not training_load:
            # Playback/export must retain this checkpoint's actual action scale,
            # not the fresh-course .18 or an assumed terminal .45.
            for key, value in action_config.items():
                if hasattr(action.cfg, key):
                    setattr(action.cfg, key, value)
            action.set_shoulder_scale(action.cfg.shoulder_action_scale)
        training_state = infos.get(Key.TRAINING_STATE)
        if training_load and training_state is not None:
            env = self.env.unwrapped
            env.common_step_counter = int(infos[Key.ENVIRONMENT_STEPS])
            motion = env.reward_manager.get_term_cfg("target_angle_smoothness").func
            for key, value in training_state["motion"].items():
                setattr(motion, key, value)
            motion.quality_totals.copy_(training_state["quality_totals"])
            self.refinement_start_lr = training_state["refinement_start_lr"]
            self.initialization = infos.get(Key.INITIALIZATION, self.initialization)
            algorithm = training_state.get("algorithm", {})
            self.alg.learning_rate = algorithm.get("learning_rate", self.alg.optimizer.param_groups[0]["lr"])
            self.alg.schedule = algorithm.get("schedule", self.alg.schedule)
            # RSL checkpoints name the last completed update; resume at the next.
            self.current_learning_iteration = (0 if infos.get("initial_weights_before_any_update")
                                               else int(state["iter"]) + 1)
            if mdp.GAIT_RECIPE == "landing_stop":
                reference = Path(path).resolve()
                self.initialization = {"type": "exact_parent_state", "parent_checkpoint": str(reference)}
            env.curriculum_manager.compute()
            self._exploration_schedule(self.current_learning_iteration)
            self._gait_schedule()
        return infos

    def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx", verbose: bool = False) -> None:
        super().export_policy_to_onnx(path, filename, verbose)
        attach_metadata_to_onnx(
            str(Path(path) / filename), policy_metadata(self._feedback_mode())
        )

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        orig_log = self.logger.log
        orig_init_writer = self.logger.init_logging_writer
        self._exploration_schedule(self.current_learning_iteration)
        self._gait_schedule()

        log_file = None

        def init_writer_and_snapshot() -> None:
            nonlocal log_file
            # Parent initializes logging after distributed parameter broadcast,
            # but before the first rollout. Save the true synchronized initial state.
            orig_init_writer()
            if self.logger.log_dir and self.gpu_global_rank == 0:
                log_file = (Path(self.logger.log_dir) / "train.log").open("a", encoding="utf-8")
            if self.current_learning_iteration == 0 and self.logger.log_dir and self.gpu_global_rank == 0:
                initial = Path(self.logger.log_dir) / "model_initial.pt"
                if initial.exists():
                    raise FileExistsError(f"Refusing to overwrite initial weights: {initial}")
                self.save(str(initial), {"initial_weights_before_any_update": True})

        def log_and_track(
            it: int,
            start_it: int,
            total_it: int,
            collect_time: float,
            learn_time: float,
            loss_dict: dict,
            learning_rate: float,
            action_std: torch.Tensor,
            rnd_weight: float | None,
            **kwargs,
        ) -> None:
            writer = getattr(self.logger, "writer", None)
            if writer is not None:
                writer.add_scalar("Schedule/std_min", self.alg.get_policy().distribution.std_min, it)
                writer.add_scalar("Schedule/entropy_coef", self.alg.entropy_coef, it)
                motion = self.env.unwrapped.reward_manager.get_term_cfg("target_angle_smoothness").func
                writer.add_scalar("Schedule/motion_quality_unlocked", int(motion.quality_unlocked), it)
                for name, value in mdp.gait_schedule(mdp.curriculum_iters(self.env.unwrapped)).items():
                    writer.add_scalar("Schedule/" + name, value, it)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                orig_log(
                    it,
                    start_it,
                    total_it,
                    collect_time,
                    learn_time,
                    loss_dict,
                    learning_rate,
                    action_std,
                    rnd_weight,
                    **kwargs,
                )
            _print_filtered(buf.getvalue(), log_file)
            if (it + 1) % 500 == 0 and it + 1 < total_it and self.gpu_global_rank == 0 and self.logger.log_dir:
                self.save(str(Path(self.logger.log_dir) / f"model_{it}.pt"))
            self._exploration_schedule(it + 1)
            self._gait_schedule()
        self.logger.log = log_and_track  # type: ignore[method-assign]
        self.logger.init_logging_writer = init_writer_and_snapshot
        try:
            return super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            if log_file is not None:
                log_file.close()
            self.logger.log = orig_log  # type: ignore[method-assign]
            self.logger.init_logging_writer = orig_init_writer
