# Copyright 2026 Marc Duclusaud
# Modified for the M1_EDU flat-ground training task. M1_EDU-specific modifications: GPL-3.0-only.
#
# Licensed under the Apache License, Version 2.0.

from mjlab.tasks.registry import register_mjlab_task

from mjlab_m1_edu.rl.runner import M1_EDUOnPolicyRunner
from mjlab_m1_edu.tasks.m1_edu_velocity_env_cfg import (
    M1_EDUVelocityRlCfg,
    make_m1_edu_velocity_env_cfg,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-M1_EDU",
    env_cfg=make_m1_edu_velocity_env_cfg(),
    play_env_cfg=make_m1_edu_velocity_env_cfg(play=True),
    rl_cfg=M1_EDUVelocityRlCfg,
    runner_cls=M1_EDUOnPolicyRunner,
)
