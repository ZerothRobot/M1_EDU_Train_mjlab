<p align="center">
  <img src="docs/media/m1-edu-front.png" alt="M1_EDU 双足机器人正视图" width="720">
</p>

# MjLab M1_EDU

[English](README.en.md)

在 mjlab 环境中训练 M1_EDU 双足机器人行走。

<p align="center">
  <a href="docs/media/simulation.mp4"><img src="docs/media/simulation.gif" alt="仿真回放" width="360"></a>
  <a href="docs/media/hardware-flat.mp4"><img src="docs/media/hardware-flat.gif" alt="平地真机" width="360"></a>
  <br>
  <a href="docs/media/sim2real.mp4">仿真与真机对比</a>
</p>

<p align="center">
  <a href="docs/media/hardware-cable.mp4"><img src="docs/media/hardware-cable.gif" alt="真机踩线" width="360"></a>
</p>

## 快速开始

已在 Ubuntu 22.04 x86-64 上验证。需要 glibc 2.34 或更新版本，以及 Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。

在项目目录安装 Python 3.12 和依赖，然后检查配置。`uv sync` 会安装带 CUDA 12.8 的 PyTorch 轮子，不会安装 NVIDIA 驱动。GPU 训练前请先在本机安装支持 CUDA 12.8 的 NVIDIA 驱动。

```bash
uv python install 3.12
uv sync --locked
nvidia-smi
uv run m1-edu-check --config-only
```

`nvidia-smi` 能列出 GPU，且右上角 CUDA 版本不低于 12.8，即可开始 GPU 训练。驱动未安装时此命令不可用，需要先安装驱动再训练。

## 关节执行器

训练从 [标准 STS3215 M6 JSON](src/mjlab_m1_edu/robot/params/sts3215_m6.json) 读取关节参数，使用 [Python BAM 执行器](src/mjlab_m1_edu/actuator/friction_dr_bam.py)，无需安装 M1_EDU 私有执行器 wheel。参数与执行器源代码来自原训练工程的标准版本，不是旧 wheel 内的辨识参数。

本仓库不附带预训练权重。使用旧执行器 wheel 生成的检查点不能在当前版本直接回放或续训。

## 回放策略

使用下节命令生成一个新检查点后，在浏览器或本机桌面窗口回放最新的 JSON 模型检查点。

```bash
uv run m1-edu-play --device cpu --viewer viser
uv run m1-edu-play --device cpu --viewer native
```

## 训练示例

训练推荐使用 RTX 4070 Laptop GPU 或更高，显存至少 8 GB。NVIDIA 驱动需事先手动安装，并支持 CUDA 12.8。可用上一节的 `nvidia-smi` 确认。

```bash
# 启动训练，使用 2048 个并行环境
bash scripts/train.sh --env.scene.num-envs 2048

# 先跑 3 次迭代，检查 GPU 训练能否启动
bash scripts/train.sh --env.scene.num-envs 2048 --agent.max-iterations 3 --agent.run-name smoke
```

新版训练检查点保存在 `logs/rsl_rl/m1_edu_velocity_json/<运行目录>/`。同目录下的 `params/env.yaml` 和 `params/agent.yaml` 记录了该次训练的配置。默认每 500 次更新保存一个检查点，文件名为 `model_<迭代号>.pt`，例如 `model_499.pt`、`model_999.pt`、`model_14999.pt`。`model_initial.pt` 是第一次更新前的权重。

继续训练时，使用新版生成的完整检查点，并保持原运行的环境数、GPU 数和执行器配置。`--agent.max-iterations` 表示追加的更新次数。

```bash
bash scripts/train.sh --env.scene.num-envs 2048 --agent.resume True \
  --agent.load-run '<运行目录>' --agent.load-checkpoint 'model_499.pt' \
  --agent.max-iterations 500
```

归档检查点时保留同一次训练的配置和关节 JSON 版本。当前执行器配置尚未验证真机表现。

查看训练曲线和可用参数。

```bash
uv run tensorboard --logdir logs
uv run m1-edu-play --help
bash scripts/train.sh --help
```

## 许可

M1_EDU 原创训练代码采用 [GPL-3.0-only](LICENSE)。来自 [mjlab_microban](https://github.com/Rhoban/mjlab_microban) 的代码保留 [Apache-2.0](LICENSE.Apache-2.0) 许可。

## 致谢

感谢 [mjlab](https://github.com/mujocolab/mjlab) 和 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 团队提供训练框架和 GPU 仿真，也感谢 Rhoban 开源 [mjlab_microban](https://github.com/Rhoban/mjlab_microban)，为本项目的行走训练提供基础。
