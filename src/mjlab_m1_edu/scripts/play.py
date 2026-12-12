"""Play an M1_EDU checkpoint with mjlab's native or browser viewer."""

import argparse
from pathlib import Path

from mjlab.scripts.play import PlayConfig, run_play
from mjlab.tasks.registry import load_rl_cfg

TASK = "Mjlab-Velocity-M1_EDU"


def latest_checkpoint(root: Path) -> Path:
    for run in sorted(root.glob("*/"), key=lambda path: path.name, reverse=True):
        models = [p for p in run.glob("model_*.pt") if p.stem[6:].isdigit() and p.is_file()]
        if models:
            return max(models, key=lambda p: int(p.stem[6:]))
    raise FileNotFoundError(
        f"No checkpoint under {root}. Train with scripts/train.sh or pass a compatible .pt path."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, help="Path to a local .pt checkpoint")
    parser.add_argument("--viewer", choices=("auto", "native", "viser"), default="auto")
    parser.add_argument("--device", help="For example cpu or cuda:0")
    args = parser.parse_args()
    try:
        path = args.checkpoint or latest_checkpoint(
            Path("logs/rsl_rl") / load_rl_cfg(TASK).experiment_name
        )
    except FileNotFoundError as e:
        parser.error(str(e))
    if not path.is_file():
        parser.error(f"Checkpoint not found: {path}")
    print(f"M1_EDU checkpoint: {path.resolve()}", flush=True)
    run_play(TASK, PlayConfig(checkpoint_file=str(path.resolve()), num_envs=1,
                              viewer=args.viewer, device=args.device))
