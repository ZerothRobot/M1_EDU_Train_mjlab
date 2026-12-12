"""Confirmed foot contacts and stable-forward overstride refinement."""

import torch

class LoadedLanding:
    def __init__(self, feet):
        self.opposite_supported = torch.zeros_like(feet, dtype=torch.bool)
        self.credit = torch.zeros_like(feet)
        self.age = torch.zeros_like(feet)
        self.impulse = torch.zeros_like(feet)

    def reset(self, ids):
        for state in vars(self).values():
            state[ids] = 0

    def confirm(self, active, continuing, air, landed, load, credit, dt):
        self.opposite_supported &= continuing[:, None]
        self.opposite_supported |= air & active[:, None] & (load.flip((1,)) >= .35)
        candidate = landed & self.opposite_supported & active[:, None]
        self.opposite_supported &= air
        keep = continuing[:, None] & ~air & (load > 0.) & (self.age < .08 - 1e-6)
        self.credit = torch.where(candidate, credit, self.credit * keep)
        self.age = torch.where(candidate, dt, (self.age + dt) * keep)
        self.impulse = torch.where(candidate, load * dt, (self.impulse + load * dt) * keep)
        return (self.credit > 0.) & (self.age >= .04 - 1e-6) & (self.impulse >= .020)


def excess_cost(lead):
    """Zero through 72 mm, full cost at 92 mm. Lead is measured at touchdown."""
    return ((lead - .072) / .020).clamp(0., 1.)


class ForwardPlacement(LoadedLanding):
    def __init__(self, feet):
        super().__init__(feet)
        self.stable_time = torch.zeros_like(feet[:, 0])
        self.reference_vx = torch.zeros_like(self.stable_time)
        self.previous_air = torch.zeros_like(feet, dtype=torch.bool)
        self.eligible_swing = torch.zeros_like(self.previous_air)
        self.window_frames = torch.zeros_like(feet, dtype=torch.long)
        self.speed_sum = torch.zeros_like(feet)
        self.window_loaded = torch.zeros_like(self.previous_air)

    def update(self, cmd, request, allowed, air, landed, xy, yaw, load, body_vx, dt, log):
        vx = cmd[:, 0]
        straight = allowed & ((request[:, 0] - vx).abs() <= .02)
        for twist in (cmd, request):
            straight &= (twist[:, 0] >= .16) & (twist[:, 0] <= .205) & (twist[:, 1].abs() <= .02) & (twist[:, 2].abs() <= .05)
        restart = (self.stable_time == 0.) | ((vx - self.reference_vx).abs() > .02)
        self.reference_vx = torch.where(restart, vx, self.reference_vx)
        self.stable_time = torch.where(straight, torch.where(restart, dt, self.stable_time + dt), 0.)
        active = self.stable_time >= .4 - 1e-6
        lift = air & ~self.previous_air & active[:, None]
        self.eligible_swing = (self.eligible_swing | lift) & active[:, None]
        candidate = landed & self.eligible_swing
        heading = torch.stack((yaw.cos(), yaw.sin()), dim=-1)[:, None]
        lead = ((xy - xy.flip((1,))) * heading).sum(-1)
        speed = vx[:, None]
        confirmed = self.confirm(active, active, air, candidate, load, 1. + excess_cost(lead), dt)
        cost = torch.where(confirmed, self.credit - 1., 0.)
        self.credit.masked_fill_(confirmed, 0.)
        self.eligible_swing &= air
        self.previous_air.copy_(air)
        # Monitor the first 160 ms from touchdown. This never contributes reward.
        frames = round(.16 / dt)
        self.window_frames = torch.where(candidate, frames, self.window_frames) * active[:, None]
        self.window_loaded = ((self.window_loaded & ~candidate) | confirmed) & (self.window_frames > 0)
        self.speed_sum = torch.where(candidate, 0., self.speed_sum) + body_vx[:, None] * (self.window_frames > 0)
        done = (self.window_frames == 1) & self.window_loaded
        slow = done & (self.speed_sum < .5 * speed * frames)
        self.window_frames = (self.window_frames - 1).clamp_min(0)
        log["Metrics/placement_eligible"] = active.float().mean()
        for name, event in (("confirmed", confirmed), ("overlong", cost > 0.), ("slow_transfer", slow)):
            log[f"Metrics/placement_{name}_per_env_s"] = event.float().sum(-1).mean() / dt
        return cost.sum(-1)
