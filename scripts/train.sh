#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec uv run --locked train Mjlab-Velocity-M1_EDU \
  --gpu-ids '[0]' --env.scene.num-envs 4096 --agent.seed 42 \
  --agent.max-iterations 15000 --agent.logger tensorboard \
  --enable-nan-guard False "$@"
