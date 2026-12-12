# Adapted from mjlab_microban. SPDX-License-Identifier: Apache-2.0
"""STS3215 BAM dynamics with current limits, friction variation and backlash."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from bam.mjlab import BamActuator, BamActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd

from mjlab_m1_edu.actuator.packet_loss import PacketLossBuffer, PacketLossCfg


def firmware_kp_vector(names, default: float, overrides: dict[str, float]) -> tuple[float, ...]:
    """Resolve nominal firmware gains without folding in randomization scales."""
    if not math.isfinite(default) or default <= 0:
        raise ValueError("Firmware kp must be positive and finite")
    patterns = [(re.compile(pattern), float(value)) for pattern, value in overrides.items()]
    if any(not math.isfinite(value) or value <= 0 for _, value in patterns):
        raise ValueError("Joint firmware kp must be positive and finite")
    values = []
    for name in names:
        matched = [value for pattern, value in patterns if pattern.fullmatch(name)]
        if len(matched) > 1:
            raise ValueError(f"Overlapping firmware kp overrides for {name}")
        values.append(matched[0] if matched else float(default))
    return tuple(values)


def backlash_from_json(path: str | Path) -> float:
    """Read peak-to-peak backlash in radians; missing or zero means rigid coupling."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "backlash" not in data:
        return 0.0
    return float(data["backlash"] or 0.0)


def install_sts3215_current_limit(act, imax: float | None) -> None:
    """Apply current limiting to the STS3215 PWM controller.

    Clamp duty so I = (duty * vin - kt * dq) / R stays within the current cap,
    then apply the PWM limit. Back EMF can make the requested current unreachable."""
    if imax is None or float(imax) <= 0.0:
        return
    act.max_current = float(imax)
    if getattr(act, "_current_limit_installed", False):
        return
    orig = act.compute_control

    def compute_control(q_target, q, dq, dt):
        volts = orig(q_target, q, dq, dt)
        cap = getattr(act, "max_current", None)
        if volts is None or cap is None:
            return volts
        vin = act.vin
        duty = volts / vin
        back_emf = act.model.kt.value * dq
        duty_span = act.model.R.value * cap / vin
        duty_center = back_emf / vin
        duty = act.backend.clamp(duty, duty_center - duty_span, duty_center + duty_span)
        duty = act.backend.clamp(duty, -act.max_pwm, act.max_pwm)
        return vin * duty

    act.compute_control = compute_control
    act._current_limit_installed = True


def motor_torque_to_link(
    tau_m: torch.Tensor, gap: torch.Tensor, half: float | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transmit motor torque when the backlash teeth engage.

    The engagement coordinate is q_in + motor_wind - q. Inclusive bounds
    prevent artificial disengagement at discrete steps exactly on a tooth."""
    if not torch.is_tensor(half) and half <= 0.0:
        return tau_m, torch.ones_like(tau_m, dtype=torch.bool)
    transmit = ((tau_m > 0) & (gap >= half)) | ((tau_m < 0) & (gap <= -half))
    transmit = transmit | (half <= 0.0)
    tau_link = torch.where(transmit, tau_m, torch.zeros_like(tau_m))
    return tau_link, transmit


def step_qin_backlash(
    q: torch.Tensor,
    dq: torch.Tensor,
    q_in: torch.Tensor,
    dq_in: torch.Tensor,
    motor_torque: torch.Tensor,
    *,
    half: float | torch.Tensor,
    armature: float,
    dt: float,
    vel_limit: float = 100.0,
    motor_wind: torch.Tensor | None = None,
    motor_wind_vel: torch.Tensor | None = None,
    engaged_side: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Advance a reduced backlash model with a persistent loaded flank.

    Positive torque loads q_in - q = +half. A loaded flank follows output
    motion, including backdriving, until torque reverses. Reversal releases
    contact and motor_wind must traverse the full gap before transmitting.
    This torque-gating approximation does not resolve gear contact impacts.
    Electrical control and output-side friction are handled separately.
    """
    if motor_wind is None:
        motor_wind = torch.zeros_like(q_in)
    if motor_wind_vel is None:
        motor_wind_vel = torch.zeros_like(q_in)
    if engaged_side is None:
        engaged_side = torch.zeros_like(q_in)
    direction = motor_torque.sign()
    retained = (engaged_side != 0) & ((direction == engaged_side) | (direction == 0))
    gap = q_in + motor_wind - q
    # Allow only floating-point roundoff at an already reached tooth.
    _, reached = motor_torque_to_link(motor_torque, gap + direction * 1e-7, half)
    transmit = retained | reached | (half <= 0.0)
    side = torch.where(direction != 0, direction, engaged_side)
    side = torch.where(transmit & (half > 0.0), side, torch.zeros_like(side))
    tau_link = torch.where(transmit, motor_torque, torch.zeros_like(motor_torque))
    if not torch.is_tensor(half) and half <= 0.0:
        return (
            q.clone(),
            dq.clone(),
            torch.zeros_like(q),
            torch.zeros_like(dq),
            tau_link,
            transmit,
            side,
        )
    inertia = max(float(armature), 1e-4)
    wvel_free = torch.clamp(
        motor_wind_vel + motor_torque / inertia * dt, -vel_limit, vel_limit
    )
    wind_free = motor_wind + wvel_free * dt
    tooth = q + side * half
    tooth = torch.where(half <= 0.0, q, tooth) if torch.is_tensor(half) else tooth
    zeros = torch.zeros_like(motor_wind)
    q_in_out = torch.where(transmit, tooth, q_in)
    dq_in_out = torch.where(transmit, dq, torch.zeros_like(dq_in))
    wind_out = torch.where(transmit, zeros, wind_free)
    wvel_out = torch.where(transmit, zeros, wvel_free)
    return q_in_out, dq_in_out, wind_out, wvel_out, tau_link, transmit, side


class FrictionDRBamActuator(BamActuator):
    """BAM adapter with joint friction scales, internal targets and backlash."""

    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        # BAM's public gain setter broadcasts into these buffers. Expand locally
        # to allow joint-specific assembly/wear profiles without changing its law.
        joints = int(self._dof_ids.numel())
        for name in ("kp_scale", "kd_scale", "default_kp_scale", "default_kd_scale"):
            setattr(self, name, getattr(self, name).expand(-1, joints).clone())
        if self.cfg.joint_kp:
            # Keep the existing per-environment/joint DR multiplier untouched.
            self._base_kp = torch.tensor(
                firmware_kp_vector(self.target_names, self._base_kp, self.cfg.joint_kp),
                dtype=torch.float32, device=device,
            ).unsqueeze(0)
        self.backlash_pp = torch.full_like(self.kp_scale, float(self.cfg.backlash))
        self.friction_scale = torch.ones_like(self.kp_scale)
        self.default_friction_scale = self.friction_scale.clone()
        self._command_packets = PacketLossBuffer(
            int(self._num_envs),
            joints,
            self._dt,
            self.cfg.command_packets,
            device,
        )
        self._q_in: torch.Tensor | None = None
        self._dq_in: torch.Tensor | None = None
        self._motor_wind: torch.Tensor | None = None
        self._motor_wind_vel: torch.Tensor | None = None
        self._engaged_side: torch.Tensor | None = None
        self._init_sts3215_internal_target(device)
        imax = getattr(self.cfg, "max_current", None)
        install_sts3215_current_limit(self._bam_model.actuator, imax)
        if imax is not None and float(imax) > 0.0:
            kt = float(self._bam_model.kt.value)
            print(
                f"[BamActuator] current_limit={float(imax):.2f} A  "
                f"stall τ≈kt·I={kt * float(imax):.2f} Nm",
                flush=True,
            )
        bl = float(getattr(self.cfg, "backlash", 0.0) or 0.0)
        if bl > 0.0:
            print(
                f"[BamActuator] backlash={bl:.4f} rad "
                f"({math.degrees(bl):.2f}° peak-to-peak)  "
                f"gap=q_in+wind-q  persistent loaded flank  encoder=q",
                flush=True,
            )

    def _init_sts3215_internal_target(self, device) -> None:
        """Initialize the internal target buffer required by the STS3215 controller."""
        act = self._bam_model.actuator
        if type(act).__name__ != "STS3215Actuator":
            return
        n = int(self._num_envs)
        j = int(self._dof_ids.numel())
        act.q_target_smooth = torch.zeros(n, j, dtype=torch.float32, device=device)

    def _sync_sts3215_internal_target(self, env_ids) -> None:
        act = self._bam_model.actuator
        qs = getattr(act, "q_target_smooth", None)
        if qs is None:
            return
        pos = self.entity.data.joint_pos[:, self._target_ids]
        if env_ids is None:
            act.q_target_smooth = pos.detach().clone()
        else:
            act.q_target_smooth[env_ids] = pos[env_ids]

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        self._sync_sts3215_internal_target(env_ids)
        if hasattr(self, "_command_packets"):
            self._command_packets.reset(env_ids)
        if env_ids is None:
            self._q_in = None
            self._dq_in = None
            self._motor_wind = None
            self._motor_wind_vel = None
            self._engaged_side = None
        elif self._q_in is not None:
            self._q_in[env_ids] = self.entity.data.joint_pos[env_ids][
                :, self._target_ids
            ]
            self._dq_in[env_ids] = 0.0
            self._motor_wind[env_ids] = 0.0
            self._motor_wind_vel[env_ids] = 0.0
            self._engaged_side[env_ids] = 0.0

    def get_command(self, data) -> ActuatorCmd:
        cmd = super().get_command(data)
        # The actor reads q+b; a commanded encoder angle t corresponds to q=t-b.
        # Leave policy targets/action feedback untouched: this is a plant error.
        return replace(
            cmd,
            position_target=cmd.position_target
            - data.encoder_bias[:, self._target_ids],
        )

    def apply_delay(self, cmd: ActuatorCmd) -> ActuatorCmd:
        cmd = super().apply_delay(cmd)
        return replace(
            cmd, position_target=self._command_packets.compute(cmd.position_target)
        )

    def _ensure_qin(self, cmd: ActuatorCmd) -> None:
        if self._q_in is None or self._dq_in is None:
            self._q_in = cmd.pos.detach().clone()
            self._dq_in = torch.zeros_like(cmd.vel)
            self._motor_wind = torch.zeros_like(cmd.pos)
            self._motor_wind_vel = torch.zeros_like(cmd.vel)
            self._engaged_side = torch.zeros_like(cmd.pos)

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        motor_torque = super().compute(cmd)
        self._ensure_qin(cmd)
        assert self._q_in is not None and self._dq_in is not None
        assert self._motor_wind is not None and self._motor_wind_vel is not None
        q_in, dq_in, wind, wvel, tau_link, _transmit, side = step_qin_backlash(
            cmd.pos,
            cmd.vel,
            self._q_in,
            self._dq_in,
            motor_torque,
            half=0.5 * self.backlash_pp,
            armature=float(self._bam_model.actuator.get_extra_inertia()),
            dt=self._dt,
            motor_wind=self._motor_wind,
            motor_wind_vel=self._motor_wind_vel,
            engaged_side=self._engaged_side,
        )
        self._q_in = q_in
        self._dq_in = dq_in
        self._motor_wind = wind
        self._motor_wind_vel = wvel
        self._engaged_side = side
        return tau_link

    def _compute_friction_budget(
        self,
        motor_torque: torch.Tensor,
        external_torque: torch.Tensor,
        stribeck_coeff: torch.Tensor,
    ) -> torch.Tensor:
        base = super()._compute_friction_budget(
            motor_torque, external_torque, stribeck_coeff
        )
        fs = getattr(self, "friction_scale", None)
        return base if fs is None else base * fs

    def set_friction_scale(self, env_ids, friction_scale: torch.Tensor) -> None:
        self.friction_scale[env_ids] = friction_scale

    def reset_friction_scale(self, env_ids) -> None:
        self.friction_scale[env_ids] = self.default_friction_scale[env_ids]


@dataclass(kw_only=True)
class FrictionDRBamActuatorCfg(BamActuatorCfg):
    joint_kp: dict[str, float] = field(default_factory=dict)
    """Nominal firmware P-gain overrides by full-match joint-name regex."""
    command_packets: PacketLossCfg = field(default_factory=PacketLossCfg)
    backlash: float = 0.0
    """Peak-to-peak gear play [rad], matching JSON backlash; zero is rigid."""
    max_current: float | None = None
    """Firmware current cap [A]; None disables the adapter-side limit."""

    def build(self, entity, target_ids, target_names) -> FrictionDRBamActuator:
        return FrictionDRBamActuator(self, entity, target_ids, target_names)


def randomize_bam_kp_friction(env, env_ids: torch.Tensor | None) -> None:
    """Apply the reference robot-wide and per-joint variation at startup."""
    actuator, = env.scene["robot"].actuators
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return
    n = env_ids.numel()
    joints = len(actuator.target_names)

    def sample(common_range, hard_bounds):
        common = torch.empty(n, 1, device=env.device).uniform_(*common_range)
        joint = torch.empty(n, joints, device=env.device).uniform_(0.95, 1.05)
        return (common * joint).clamp(*hard_bounds)

    actuator.set_gains(env_ids, kp_scale=sample((0.90, 1.10), (0.85, 1.15)))
    actuator.set_friction_scale(env_ids, sample((0.85, 1.25), (0.80, 1.30)))
