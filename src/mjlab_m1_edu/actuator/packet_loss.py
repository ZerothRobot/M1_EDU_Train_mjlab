# Adapted from mjlab_microban. SPDX-License-Identifier: Apache-2.0
"""Bounded sample-and-hold outages shared by training and native replay."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PacketLossCfg:
    affected_fraction: float = 0.0
    interval_s: tuple[float, float] = (2.0, 5.0)
    burst_s: tuple[float, float] = (0.02, 0.04)
    whole_frame_fraction: float = 0.2

    def __post_init__(self):
        if (
            not 0 <= self.affected_fraction <= 1
            or not 0 <= self.whole_frame_fraction <= 1
        ):
            raise ValueError("Packet loss fractions must be in [0, 1].")
        for bounds in (self.interval_s, self.burst_s):
            if (
                not all(math.isfinite(x) for x in bounds)
                or not 0 < bounds[0] <= bounds[1]
            ):
                raise ValueError(
                    "Packet loss durations must be positive ordered finite bounds."
                )
        if self.interval_s[0] <= self.burst_s[1]:
            raise ValueError("Outages must leave a healthy interval between bursts.")


COMMAND_PACKET_LOSS = PacketLossCfg(affected_fraction=0.20)
JOINT_PACKET_LOSS = PacketLossCfg(affected_fraction=0.20, interval_s=(3.0, 6.0))
IMU_PACKET_LOSS = PacketLossCfg(
    affected_fraction=0.10,
    interval_s=(4.0, 8.0),
    whole_frame_fraction=1.0,
)


class PacketLossBuffer:
    """Hold one channel or the whole packet, then accept the newest sample.

    Values have shape (environments, channels, ...). Trailing fields belonging to
    one channel (e.g. q and dq) always freeze together. Affected robots are chosen
    once; resetting episodes clears held samples but preserves that population.
    """

    def __init__(self, num_envs, channels, dt, cfg, device="cpu", generator=None):
        if not math.isfinite(dt) or dt <= 0 or channels < 1:
            raise ValueError("Packet buffer requires positive dt and channel count.")
        self.cfg, self.dt, self.channels = cfg, float(dt), channels
        self.device, self.generator = device, generator
        self.affected = self._uniform((num_envs,)) < cfg.affected_fraction
        self.activation_rank = self._uniform((num_envs,))
        self.strength = 1.0
        self.next_event = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.remaining = torch.zeros_like(self.next_event)
        self.mask = torch.zeros(num_envs, channels, dtype=torch.bool, device=device)
        self.initialized = torch.zeros_like(self.affected)
        self.event_count = torch.zeros_like(self.next_event)
        self.value = None
        self.reset()

    def _uniform(self, shape):
        return torch.rand(shape, device=self.device, generator=self.generator)

    def _steps(self, bounds, count):
        lo, hi = (max(1, math.ceil(x / self.dt - 1e-8)) for x in bounds)
        return torch.randint(
            lo, hi + 1, (count,), device=self.device, generator=self.generator
        )

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(len(self.affected), device=self.device)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(len(self.affected), device=self.device)[env_ids]
        self.next_event[env_ids] = self._steps(self.cfg.interval_s, len(env_ids))
        self.remaining[env_ids] = 0
        self.mask[env_ids] = False
        self.initialized[env_ids] = False
        self.event_count[env_ids] = 0
        if self.value is not None:
            self.value[env_ids] = 0

    def compute(self, values):
        if self.cfg.affected_fraction == 0 or self.strength <= 0:
            return values
        if self.value is None:
            self.value = values.detach().clone()
        # Fixed-size draws avoid host synchronization in the physics loop.
        count = len(self.affected)
        start = (
            self.affected
            & (self.activation_rank < self.strength)
            & self.initialized
            & (self.next_event <= 0)
            & (self.remaining == 0)
        )
        channel = torch.randint(
            self.channels, (count,), device=self.device, generator=self.generator
        )
        full = self._uniform((count,)) < self.cfg.whole_frame_fraction
        mask = (
            torch.arange(self.channels, device=self.device)[None, :] == channel[:, None]
        )
        self.mask = torch.where(start[:, None], mask | full[:, None], self.mask)
        self.remaining = torch.where(
            start, self._steps(self.cfg.burst_s, count), self.remaining
        )
        self.next_event = torch.where(
            start, self._steps(self.cfg.interval_s, count), self.next_event
        )
        self.event_count += start.long()
        hold = self.mask & (self.remaining > 0)[:, None] & self.initialized[:, None]
        hold = hold.reshape(*hold.shape, *([1] * (values.ndim - 2)))
        self.value = torch.where(hold, self.value, values).detach()
        self.initialized.fill_(True)
        self.remaining.sub_(1).clamp_(min=0)
        self.next_event.sub_(1)
        return self.value
