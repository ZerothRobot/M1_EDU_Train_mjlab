"""Sensor residuals and telemetry tools shared by replay and explicit diagnostics.

Manufacturing residuals are sampled at startup and remain fixed across episodes.
Only packet histories are cleared on reset. No additional IMU delay is introduced.
"""

import math
from dataclasses import dataclass, field

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz

from mjlab_m1_edu.actuator.packet_loss import (
    IMU_PACKET_LOSS,
    JOINT_PACKET_LOSS,
    PacketLossBuffer,
    PacketLossCfg,
)

IMU_SIGN = (-1.0, -1.0, 1.0)


@dataclass(frozen=True)
class SensorProfileCfg:
    nominal_fraction: float = 0.25
    mounting_angle_rad: float = math.radians(1.0)
    mounting_pitch_angle_rad: float | None = None
    mounting_roll_angle_rad: float | None = None
    gyro_bias_rad_s: float = 0.02
    gyro_noise_rad_s: float = 0.5
    gravity_noise: float = 0.05
    reduced_noise_fraction: float = 0.0
    reduced_noise_scale_range: tuple[float, float] = (0.3, 0.6)
    joint_position_noise_rad: float = 0.001
    joint_velocity_noise_rad_s: float = 0.1
    imu_packets: PacketLossCfg = field(default_factory=lambda: IMU_PACKET_LOSS)
    joint_packets: PacketLossCfg = field(default_factory=lambda: JOINT_PACKET_LOSS)

    def __post_init__(self):
        if not 0 <= self.nominal_fraction <= 1:
            raise ValueError("Nominal sensor fraction must be in [0, 1].")
        if not 0 <= self.reduced_noise_fraction <= 1:
            raise ValueError("Reduced-noise fraction must be in [0, 1].")
        if len(self.reduced_noise_scale_range) != 2 or not (
            0
            <= self.reduced_noise_scale_range[0]
            <= self.reduced_noise_scale_range[1]
            <= 1
        ):
            raise ValueError("Reduced-noise scales must be ordered within [0, 1].")
        magnitudes = (
            self.mounting_angle_rad,
            self.gyro_bias_rad_s,
            self.gyro_noise_rad_s,
            self.gravity_noise,
            self.joint_position_noise_rad,
            self.joint_velocity_noise_rad_s,
        )
        if self.mounting_pitch_angle_rad is not None:
            magnitudes += (self.mounting_pitch_angle_rad,)
        if self.mounting_roll_angle_rad is not None:
            magnitudes += (self.mounting_roll_angle_rad,)
        for value in magnitudes:
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Sensor residual and noise magnitudes must be finite and nonnegative."
                )


def transform_imu(angular_real, gravity, angles, bias):
    """Rotate physical axes before applying the deployed gyro sign convention."""
    rotation = quat_from_euler_xyz(*angles.unbind(-1))
    sign = angular_real.new_tensor(IMU_SIGN)
    angular = quat_apply_inverse(rotation, angular_real * sign) + bias
    return angular * sign, quat_apply_inverse(rotation, gravity)


class SensorProfile:
    def __init__(self, num_envs, num_joints, dt, cfg, device="cpu", generator=None):
        self.cfg, self.device, self.generator = cfg, device, generator
        nominal = self._uniform((num_envs, 1)) < cfg.nominal_fraction
        pitch = (
            cfg.mounting_angle_rad
            if cfg.mounting_pitch_angle_rad is None
            else cfg.mounting_pitch_angle_rad
        )
        roll = (
            cfg.mounting_angle_rad
            if cfg.mounting_roll_angle_rad is None
            else cfg.mounting_roll_angle_rad
        )
        angle_limits = torch.tensor(
            (roll, pitch, cfg.mounting_angle_rad), device=device
        )
        self.angles = self._noise((num_envs, 3), angle_limits).masked_fill(nominal, 0)
        self.bias = self._noise((num_envs, 3), cfg.gyro_bias_rad_s).masked_fill(
            nominal, 0
        )
        # Noise strength is a persistent robot property, independent of mounting.
        # Default profiles preserve historical replay strength and RNG ordering.
        self.imu_noise_scale = torch.ones((num_envs, 1), device=device)
        if cfg.reduced_noise_fraction > 0:
            reduced = self._uniform((num_envs, 1)) < cfg.reduced_noise_fraction
            lo, hi = cfg.reduced_noise_scale_range
            scale = lo + (hi - lo) * self._uniform((num_envs, 1))
            self.imu_noise_scale = torch.where(reduced, scale, self.imu_noise_scale)
        self.imu_packets = PacketLossBuffer(
            num_envs, 1, dt, cfg.imu_packets, device, generator
        )
        self.joint_packets = PacketLossBuffer(
            num_envs, num_joints, dt, cfg.joint_packets, device, generator
        )

    def _uniform(self, shape):
        return torch.rand(shape, device=self.device, generator=self.generator)

    def _noise(self, shape, magnitude):
        return (self._uniform(shape) * 2 - 1) * magnitude

    def read_imu(
        self,
        angular,
        gravity,
        corruption=True,
        severity=1.0,
        refinement=None,
        noise_refinement=None,
    ):
        residual_scale = severity if refinement is None else refinement
        angular, gravity = transform_imu(
            angular, gravity, self.angles * residual_scale, self.bias * residual_scale
        )
        values = torch.cat((angular, gravity), dim=-1)
        if not corruption:
            return values
        noise_scale = self.imu_noise_scale * severity
        gyro_noise = self.cfg.gyro_noise_rad_s * noise_scale
        gravity_noise = self.cfg.gravity_noise * noise_scale
        if refinement is not None:
            # Begin with the original observation noise, then add fleet profiles.
            noise_refinement = (
                refinement if noise_refinement is None else noise_refinement
            )
            gyro_noise = 0.15 + noise_refinement * (
                self.cfg.gyro_noise_rad_s * self.imu_noise_scale - 0.15
            )
            gravity_noise = 0.05 + noise_refinement * (
                self.cfg.gravity_noise * self.imu_noise_scale - 0.05
            )
            self.imu_packets.strength = refinement
        values[:, :3] += self._noise(
            angular.shape, gyro_noise
        )
        values[:, 3:] += self._noise(
            gravity.shape, gravity_noise
        )
        # Freeze the complete measured packet, including its sampled white noise.
        return self.imu_packets.compute(values[:, None, :])[:, 0, :]

    def read_joints(self, position, velocity, quantum, corruption=True, refinement=1.0):
        velocity = torch.round(velocity / quantum) * quantum
        if corruption:
            position = position + self._noise(
                position.shape, self.cfg.joint_position_noise_rad * refinement
            )
            velocity = velocity.clamp(-9, 9) + self._noise(
                velocity.shape, self.cfg.joint_velocity_noise_rad_s
            )
        values = torch.stack((position, velocity), dim=-1)
        if corruption:
            self.joint_packets.strength = refinement
            values = self.joint_packets.compute(values)
        return values[..., 0], values[..., 1]

    def reset_imu(self, env_ids=None):
        self.imu_packets.reset(env_ids)
