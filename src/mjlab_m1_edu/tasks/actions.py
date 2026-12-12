"""Task-specific action terms."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

from mjlab_m1_edu.robot.m1_edu_constants import (
    ACTION_MAX_DELTA_RAD,
    HIP_YAW_ACTION_INDICES,
    POLICY_JOINT_NAMES,
    SHOULDER_PITCH_ACTION_INDICES,
    SHOULDER_PITCH_ACTION_SCALE,
    SHOULDER_PITCH_FULL_SPEED,
    SHOULDER_STOP_RATE,
    STEPS_PER_ENV,
)

# Clip shoulder pitch independently without changing leg action bounds.
SHOULDER_PITCH_RAW_LIMIT = 1.0


class RelativeHeadingCommand:
    """Relative yaw feedback, shared by training and native playback.

    Input yaw is radians, positive in the same direction as command wz. This
    has no global position reference. Explicit turn/stop clears the latch;
    changing straight speed or direction retains it. Never quantize correction.
    """

    def __init__(self, num_envs: int, device: str) -> None:
        self.target = torch.zeros(num_envs, device=device)
        self.error = torch.zeros_like(self.target)
        self.active = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.blend = torch.zeros_like(self.target)

    def reset(self, ids=slice(None)) -> None:
        self.active[ids] = False
        self.error[ids] = 0.0
        self.blend[ids] = 0.0

    def resolve(self, intent, yaw, dt, enabled=True, recovery=False):
        straight = (intent[:, 0].abs() > .05) & (intent[:, 2].abs() <= .02)
        straight &= torch.as_tensor(enabled, device=intent.device)
        entry = straight & ~self.active
        self.target.copy_(torch.where(entry, yaw, self.target))
        delta = self.target - yaw
        wrapped = torch.atan2(torch.sin(delta), torch.cos(delta))
        self.error.copy_(torch.where(straight & ~entry,
            self.error + (1 - math.exp(-dt / .5)) * (wrapped - self.error), 0.0))
        allowed = straight & ~torch.as_tensor(recovery, device=intent.device)
        self.blend.copy_(torch.where(allowed, (self.blend + dt / .3).clamp_max(1), 0.0))
        self.active.copy_(straight)
        result = intent.clone()
        result[:, 2] = torch.where(straight,
            (.8 * self.error).clamp(-.08, .08) * self.blend, intent[:, 2])
        return result


# Historical checkpoints retain forward-speed scaling through saved metadata.


class ShoulderBoundedMean(torch.nn.Module):
    """Smooth shoulder-only mean transform, shared by sampling and export."""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        mask = torch.zeros(output_dim, dtype=torch.bool)
        mask[list(SHOULDER_PITCH_ACTION_INDICES)] = True
        self.register_buffer("shoulder_mask", mask)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.where(
            self.shoulder_mask, (2.0 / math.pi) * torch.atan(value), value
        )


def shoulder_pitch_scale_factor(
    command: torch.Tensor,
    full_speed: float = SHOULDER_PITCH_FULL_SPEED,
    command_gate: bool = False,
) -> torch.Tensor:
    """Scale shoulder-pitch authority with fore-aft walking demand only."""
    if command_gate:
        return command.abs().sum(dim=-1).gt(0).to(command.dtype)
    linear = command[:, 0].abs().clamp(min=0.0, max=full_speed) / full_speed
    return linear.square() * (3.0 - 2.0 * linear)


def shoulder_motion_scale(
    leg_velocity: torch.Tensor, previous: torch.Tensor, dt: float
) -> torch.Tensor:
    """Smooth measured activity; no switching at individual foot touchdowns.

    RMS below .2 rad/s rejects quiet feedback noise. Full authority at .6 rad/s.
    The .15s blend is part of the exported v323 action contract.
    """
    rms = leg_velocity.square().mean(dim=-1).sqrt()
    x = ((rms - 0.2) / 0.4).clamp(0, 1)
    desired = x.square() * (3 - 2 * x)
    return previous + (1 - math.exp(-dt / 0.15)) * (desired - previous)


class HipPhaseArm:
    """Contralateral shoulder reference driven by measured alternating hip excursions."""
    def __init__(self, count, device):
        self.state = torch.zeros((9, count), device=device)

    def reset(self, ids=slice(None)):
        self.state[:, ids] = 0.

    def step(self, hip, hip_rate, vx, wz, dt, limit_deg):
        center, prev_side, age, half, swings, envelope, offset, velocity, gate = self.state.unbind()
        center.lerp_(hip, 1. - math.exp(-dt / .45))
        differential = hip - center
        age.add_(dt).clamp_max_(1.)
        side = torch.where(differential.abs() > .035, differential.sign(), prev_side)
        cross = (side != prev_side) & (prev_side != 0.)
        valid = cross & (age >= .13) & (age <= .53)
        half.copy_(torch.where(valid, torch.where(swings > 0, .55*half + .45*age, age), half))
        swings.copy_(torch.where(valid, (swings+1).clamp_max(2), torch.where(cross | (age>.53), 0., swings)))
        age.masked_fill_(side != prev_side, 0.)
        prev_side.copy_(side)
        # A decaying peak normalizes the waveform without magnifying quiet encoder noise.
        envelope.copy_(torch.maximum(differential.abs(), envelope*math.exp(-dt/.95)))
        enabled = (swings >= 2) & (age <= (1.4*half).clamp(.18,.53)) & (wz.abs() <= .05)
        scale = (vx.abs()/.20).clamp(0.,1.)
        gate.lerp_(enabled.float()*scale.square()*(3.-2.*scale), 1.-math.exp(-dt/.12))
        s = half / math.pi
        amplitude = torch.minimum(3.*s, 30.*s.square()).clamp_max(math.radians(limit_deg))
        amplitude = torch.where(vx < 0, amplitude.clamp_max(math.radians(12.)), amplitude)
        phase = ((differential + .04 * hip_rate) / envelope.clamp_min(.05)).clamp(-1., 1.)
        desired = amplitude * gate * phase
        # Limit target speed and acceleration on the way into and out of the gait.
        error = desired - offset
        wanted = error.sign() * torch.minimum(error.abs()/dt,((60.*error.abs()+(15.*dt)**2).sqrt()-15.*dt)).clamp_max(3.)
        velocity.add_((wanted-velocity).clamp(-30.*dt,30.*dt))
        offset.add_(velocity*dt)
        return torch.stack((offset,-offset),dim=-1)


class DynamicShoulderJointPositionAction(JointPositionAction):
    """Joint position action with speed-dependent shoulder pitch amplitude."""

    cfg: DynamicShoulderJointPositionActionCfg

    def __init__(
        self, cfg: DynamicShoulderJointPositionActionCfg, env: ManagerBasedRlEnv
    ) -> None:
        super().__init__(cfg, env)
        shoulder_ids = tuple(
            index
            for index, name in enumerate(self.target_names)
            if "shoulder_pitch" in name
        )
        if shoulder_ids != SHOULDER_PITCH_ACTION_INDICES:
            raise RuntimeError(
                "shoulder pitch action order changed: "
                f"expected {SHOULDER_PITCH_ACTION_INDICES}, got {shoulder_ids}"
            )
        self._shoulder_ids = shoulder_ids
        asset = env.scene["robot"]
        self._leg_motion_ids = [
            asset.joint_names.index(name) for name in POLICY_JOINT_NAMES[:12]
        ]
        self._shoulder_motion = torch.zeros(env.num_envs, device=env.device)
        self.hip_arm = HipPhaseArm(env.num_envs, env.device) if cfg.hip_phase_arm else None
        self._processed_actions.copy_(self._offset)
        self._previous_processed_actions = self._processed_actions.clone()
        self._requested_actions = self._processed_actions.clone()
        self._request_delta = torch.zeros_like(self._processed_actions)

    @property
    def request_delta(self) -> torch.Tensor:
        """Change in position requests before the slew guard, in radians."""
        return self._request_delta

    def hip_arm_limit_deg(self) -> float:
        iteration = self._env.common_step_counter // STEPS_PER_ENV
        return 4. + 11. * min(max((iteration - 1500) / 5500., 0.), 1.)

    def set_shoulder_scale(self, scale: float) -> None:
        """Keep runtime, saved configuration and ONNX metadata on one scale."""
        self.cfg.shoulder_action_scale = float(scale)
        self.cfg.scale[r".*shoulder_pitch.*"] = float(scale)
        self._scale[:, self._shoulder_ids] = float(scale)

    def set_hip_yaw_scale(self, scale: float) -> None:
        self.cfg.scale[r".*hip_yaw.*"] = scale
        self._scale[:, HIP_YAW_ACTION_INDICES] = scale

    @property
    def target_delta(self) -> torch.Tensor:
        """Change in issued position targets after the slew guard, in radians."""
        return self._processed_actions - self._previous_processed_actions

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        super().reset(env_ids)
        if getattr(self, "hip_arm", None) is not None:
            self.hip_arm.reset(env_ids)
        if hasattr(self, "_shoulder_motion"):
            self._shoulder_motion[env_ids] = 0
        self._processed_actions[env_ids] = self._offset[env_ids]
        self._previous_processed_actions[env_ids] = self._offset[env_ids]
        self._requested_actions[env_ids] = self._offset[env_ids]
        self._request_delta[env_ids] = 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        self._previous_processed_actions.copy_(self._processed_actions)
        super().process_actions(actions)
        command = self._env.command_manager.get_command(self.cfg.command_name)
        factor = shoulder_pitch_scale_factor(
            command,
            getattr(self.cfg, "shoulder_full_speed", SHOULDER_PITCH_FULL_SPEED),
            getattr(self.cfg, "shoulder_command_gate", False),
        ).unsqueeze(-1)
        if getattr(self.cfg, "shoulder_motion_gate", False):
            velocity = self._env.scene["robot"].data.joint_vel[:, self._leg_motion_ids]
            self._shoulder_motion = shoulder_motion_scale(
                velocity, self._shoulder_motion, self._env.step_dt
            )
            factor = factor * self._shoulder_motion[:, None]
        shoulder_raw = torch.clamp(
            self._raw_actions[:, self._shoulder_ids],
            min=-SHOULDER_PITCH_RAW_LIMIT,
            max=SHOULDER_PITCH_RAW_LIMIT,
        )
        self._processed_actions[:, self._shoulder_ids] = (
            shoulder_raw
            * getattr(self.cfg, "shoulder_action_scale", SHOULDER_PITCH_ACTION_SCALE)
            * factor
            + self._offset[:, self._shoulder_ids]
        )
        # Zero shoulder authority returns shoulders gradually; leg requests retain
        # their original authority and the policy sees the zero command now.
        previous = self._previous_processed_actions[:, self._shoulder_ids]
        requested = self._processed_actions[:, self._shoulder_ids]
        stop_rate = getattr(self.cfg, "shoulder_stop_rate", SHOULDER_STOP_RATE)
        limit = stop_rate * float(self._env.step_dt)
        returning = previous + (requested - previous).clamp(-limit, limit)
        self._processed_actions[:, self._shoulder_ids] = torch.where(
            ((factor[:, 0] == 0) & (stop_rate > 0))[:, None],
            returning,
            requested,
        )
        if getattr(self, "hip_arm", None) is not None:
            data = self._env.scene["robot"].data
            left, right = self._leg_motion_ids[2], self._leg_motion_ids[8]
            hip = .5 * (data.joint_pos[:, right] - data.joint_pos[:, left])
            rate = .5 * (data.joint_vel[:, right] - data.joint_vel[:, left])
            reference = self.hip_arm.step(hip, rate, command[:, 0], command[:, 2],
                                          self._env.step_dt, self.hip_arm_limit_deg())
            self._processed_actions[:, self._shoulder_ids] = self._offset[:, self._shoulder_ids] + reference
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions,
                min=self._clip[:, :, 0],
                max=self._clip[:, :, 1],
            )
        # Price requests before distinct outputs collapse to one guarded delta.
        self._request_delta.copy_(self._processed_actions - self._requested_actions)
        self._requested_actions.copy_(self._processed_actions)
        # Match the deployment slew guard; smoothness is learned via motion cost.
        delta = self._processed_actions - self._previous_processed_actions
        delta = torch.clamp(delta, min=-ACTION_MAX_DELTA_RAD, max=ACTION_MAX_DELTA_RAD)
        self._processed_actions = self._previous_processed_actions + delta
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions,
                min=self._clip[:, :, 0],
                max=self._clip[:, :, 1],
            )


@dataclass(kw_only=True)
class DynamicShoulderJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for the dynamic shoulder action term."""

    command_name: str = "twist"
    shoulder_action_scale: float = SHOULDER_PITCH_ACTION_SCALE
    shoulder_full_speed: float = SHOULDER_PITCH_FULL_SPEED
    shoulder_stop_rate: float = 0.0
    shoulder_command_gate: bool = False
    # Only archived v323 checkpoints opt into measured-leg activity gating.
    shoulder_motion_gate: bool = False
    hip_phase_arm: bool = False

    def build(self, env: ManagerBasedRlEnv) -> DynamicShoulderJointPositionAction:
        return DynamicShoulderJointPositionAction(self, env)


def limit_velocity_command(
    previous: torch.Tensor,
    requested: torch.Tensor,
    acceleration: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Rate-limit command axes; reach small targets exactly without a dead zone.

    Zero acceleration disables that axis's limiter for historical checkpoints.
    """
    delta = requested - previous
    step = acceleration * dt
    limited = previous + torch.maximum(torch.minimum(delta, step), -step)
    return torch.where((acceleration <= 0) | (delta.abs() <= step), requested, limited)
