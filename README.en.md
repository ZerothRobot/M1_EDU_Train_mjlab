<p align="center">
  <img src="docs/media/m1-edu-front.png" alt="Front view of the M1_EDU biped" width="720">
</p>

# MjLab M1_EDU

[中文](README.md)

Train the M1_EDU biped to walk in mjlab.

<p align="center">
  <a href="docs/media/simulation.mp4"><img src="docs/media/simulation.gif" alt="Simulation replay" width="360"></a>
  <a href="docs/media/hardware-flat.mp4"><img src="docs/media/hardware-flat.gif" alt="Flat-ground hardware run" width="360"></a>
  <br>
  <a href="docs/media/sim2real.mp4">Simulation vs. Hardware</a>
</p>

<p align="center">
  <a href="docs/media/hardware-cable.mp4"><img src="docs/media/hardware-cable.gif" alt="Walking over a cable" width="360"></a>
</p>

## Getting Started

Tested on Ubuntu 22.04 x86-64. Requires glibc 2.34 or newer, Git, and [uv](https://docs.astral.sh/uv/getting-started/installation/).

From the project directory, install Python 3.12 and the dependencies, then check the configuration. `uv sync` installs the PyTorch wheel built for CUDA 12.8. It does not install the NVIDIA driver. Install a driver that supports CUDA 12.8 before GPU training. A CPU-only playback install still downloads that CUDA wheel.

```bash
uv python install 3.12
uv sync --locked
nvidia-smi
uv run m1-edu-check --config-only
```

GPU training can start when `nvidia-smi` lists the GPU and the CUDA version in the corner is 12.8 or newer. If the driver is not installed, this command fails; install the driver before training.

## Joint Actuators

Training reads joint parameters from the [standard STS3215 M6 JSON](src/mjlab_m1_edu/robot/params/sts3215_m6.json) and uses the [Python BAM actuator](src/mjlab_m1_edu/actuator/friction_dr_bam.py). Both come from the standard configuration in the earlier training project. The private M1_EDU actuator wheel and its identified parameters are not used.

This repository does not include pretrained weights. Checkpoints created with the old actuator wheel cannot be replayed or resumed in this version.

## Policy Replay

After creating a new checkpoint with the training commands below, replay the latest JSON-model checkpoint in a browser or desktop window.

```bash
uv run m1-edu-play --device cpu --viewer viser
uv run m1-edu-play --device cpu --viewer native
```

## Training Examples

We recommend an RTX 4070 Laptop GPU or better with at least 8 GB of VRAM. Install the NVIDIA driver yourself first; it must support CUDA 12.8. Confirm it with `nvidia-smi` from the previous section.

```bash
# Train with 2,048 parallel environments
bash scripts/train.sh --env.scene.num-envs 2048

# Run three iterations to check that GPU training starts
bash scripts/train.sh --env.scene.num-envs 2048 --agent.max-iterations 3 --agent.run-name smoke
```

New checkpoints are saved under `logs/rsl_rl/m1_edu_velocity_json/<run-directory>/`. The run's configuration is saved in `params/env.yaml` and `params/agent.yaml`. A checkpoint is saved every 500 updates as `model_<iteration>.pt`, for example `model_499.pt`, `model_999.pt`, and `model_14999.pt`. `model_initial.pt` contains the weights before the first update.

To resume, use a full checkpoint created with the JSON actuator model and keep the original environment count, GPU count, and actuator configuration. `--agent.max-iterations` specifies how many updates to add.

```bash
bash scripts/train.sh --env.scene.num-envs 2048 --agent.resume True \
  --agent.load-run '<run-directory>' --agent.load-checkpoint 'model_499.pt' \
  --agent.max-iterations 500
```

Archive each checkpoint with its run configuration and the corresponding joint JSON revision. Policies trained with the current actuator configuration have not been validated on hardware.

View training curves and list available options.

```bash
uv run tensorboard --logdir logs
uv run m1-edu-play --help
bash scripts/train.sh --help
```

## License

Training code written for M1_EDU is licensed under [GPL-3.0-only](LICENSE). Code from [mjlab_microban](https://github.com/Rhoban/mjlab_microban) retains its [Apache-2.0](LICENSE.Apache-2.0) license.

## Acknowledgments

Thanks to the [mjlab](https://github.com/mujocolab/mjlab) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) teams for the training framework and GPU simulation, and to Rhoban for releasing [mjlab_microban](https://github.com/Rhoban/mjlab_microban), which provided the foundation for this project's walking task.
