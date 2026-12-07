# ROPI: Soft Order-Preserving Imitation Learning from Observations

This repository contains the code accompanying **Soft Order-Preserving Imitation Learning from Observations** by Chenyu Wang, Tingting Long, and Sheng Yue (AAAI 2027). Chenyu Wang and Tingting Long contributed equally; Sheng Yue is the corresponding author.

ROPI constructs imitation rewards from observation-only expert demonstrations using an order-aware optimal transport plan. It combines an inverse-difference moment with a structured temporal prior and extends the prior to periodic behavior. The provided implementations cover Meta-World manipulation tasks and MuJoCo locomotion tasks.

## Contents

| Path | Description |
| --- | --- |
| `code/MetaWorld_ROPI/` | Meta-World training code, reward implementation, and demonstration generator |
| `code/MuJoCo_ropi_cycle_prior/` | MuJoCo training code with a cycle-aware temporal prior |
| `scripts/` | Convenience launch scripts |
| `requirements/` | Environment and dependency specifications |

**Expert demonstrations are not included in this release.** The launch scripts require local demonstration files before training. The repository includes generators for Meta-World and MuJoCo. The MuJoCo generator trains a PPO policy or loads an existing Stable-Baselines3 policy before collecting demonstrations. No pretrained models or experiment results are included.

## Requirements

- Linux with Python 3.8 is recommended; the two workflows use separate environments.
- MuJoCo 2.1 and `mujoco-py` are required for the legacy Gym/MuJoCo environments used by this code.
- An appropriate GPU, CUDA/PyTorch installation, and OpenGL/EGL libraries are needed for the provided GPU and headless rendering configuration.
- Installing Meta-World and pretrained torchvision model weights may require network access. Dependency versions and available Python/CUDA combinations can affect installation.

Set the MuJoCo paths for your system before running the scripts:

```bash
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=egl
```

Replace the MuJoCo path or rendering backend if your installation differs.

### Meta-World environment

```bash
conda env create -f requirements/metaworld_ropi_conda_env.yml
conda activate metaworld_ropi
pip install -r requirements/metaworld_ropi_requirements.txt
```

Meta-World source code and assets are not vendored; the requirements file lists the external `metaworld` package.

### MuJoCo environment

```bash
conda create -n mujoco_ropi_cycle_prior python=3.8
conda activate mujoco_ropi_cycle_prior
pip install -r requirements/mujoco_ropi_cycle_prior_requirements.txt
```

## Expert demonstrations

The top-level launch scripts expect this layout:

```text
data/
├── metaworld_expert_demos/<task>/expert_demos.pkl
└── mujoco_expert_trajectories/<task>/expert_demos.pkl
```

For example, the default locations for the commands below are `data/metaworld_expert_demos/plate-slide-v2/expert_demos.pkl` and `data/mujoco_expert_trajectories/Hopper-v2/expert_demos.pkl`.

Generate a Meta-World demonstration with a scripted policy:

```bash
conda activate metaworld_ropi
python code/MetaWorld_ROPI/metaworld_generate_expert/generate_demo.py \
  --env_names plate-slide-v2 \
  --num_demos 1 \
  --output_dir data/metaworld_expert_demos
```

The generator saves pixel and state observations, actions, rewards, and larger pixel observations. Scripted policies may fail on individual attempts; `--max_attempts` controls the number of attempts.

**Meta-World compatibility:** the demonstration generator uses `argparse.BooleanOptionalAction`, which requires Python 3.9 or later, while the supplied Meta-World Conda configuration specifies Python 3.8. Resolve this mismatch and verify the dependencies before using the generator.

### Generate MuJoCo demonstrations

The MuJoCo generator requires a working Gym 0.21 / MuJoCo installation as described above. Install Stable-Baselines3 1.8.0 in the MuJoCo environment:

```bash
conda activate mujoco_ropi_cycle_prior
pip install stable-baselines3==1.8.0
```

To train a PPO policy with the environment reward and collect one demonstration:

```bash
python code/MuJoCo_ropi_cycle_prior/generate_expert_demos.py \
  --env Hopper-v2 --train-steps 1000000 \
  --save-model models/hopper_ppo.zip --num-demos 1
```

The number of training steps is an example, not a guarantee of expert performance. Inspect the printed undiscounted returns and evaluate the policy against a suitable task-specific threshold. To require a minimum return, add `--min-return VALUE`. Train for longer or tune PPO if the policy does not reach the desired quality. These demonstrations are not necessarily the ones used in the paper.

Alternatively, collect from a compatible existing Stable-Baselines3 model:

```bash
python code/MuJoCo_ropi_cycle_prior/generate_expert_demos.py \
  --env Hopper-v2 --model models/hopper_ppo.zip --algorithm PPO \
  --num-demos 1 --max-attempts 100
```

For an existing SAC or TD3 model, set `--algorithm SAC` or `--algorithm TD3`. The policy must match the environment's observation/action spaces and use raw observations: saved observation-normalization wrappers such as `VecNormalize` are not restored by this script. Model files must come from a trusted source. Gym `-v2` environments require the corresponding legacy MuJoCo setup. Use `--help` for all options.

By default, the generator saves `data/mujoco_expert_trajectories/Hopper-v2/expert_demos.pkl`; change the environment or use `--output` to choose another path. An existing output file is overwritten. Each pickle contains a list of fixed-length NumPy object arrays with `[state, action, reward, next_state]` transitions, in the order expected by ROPI. By default, each trajectory has 1,000 steps; use `--horizon` for another common length. Episodes that terminate earlier or fail `--min-return` are rejected. If the requested number cannot be collected within `--max-attempts`, no dataset is written. The ROPI loader also supports legacy `.npy` data through `--experts_path`. Training uses expert observations; the stored trajectories contain additional fields.

## Training

Run commands from the repository root after preparing the corresponding environment and demonstration.

### Meta-World

```bash
conda activate metaworld_ropi
bash scripts/run_metaworld_ropi.sh plate-slide-v2
```

For a short smoke run:

```bash
NUM_TRAIN_FRAMES=20000 NUM_SEED_FRAMES=1000 \
  bash scripts/run_metaworld_ropi.sh plate-slide-v2
```

The wrapper defaults to pixel observations, one demonstration, `lambda1=50`, and `lambda2=0.1`. For additional command-line options, see `code/MetaWorld_ROPI/IL/train_ropi_metaworld.py`. The shell wrapper exposes `EXTRA_ARGS`; for example, `EXTRA_ARGS="--seed 0"` passes a seed to the training entry point.

### MuJoCo

```bash
conda activate mujoco_ropi_cycle_prior
bash scripts/run_mujoco_ropi_cycle_prior.sh Hopper-v2
```

The wrapper supports task names including `Hopper-v2`, `Walker2d-v2`, `HalfCheetah-v2`, `Ant-v2`, and `Swimmer-v2`, provided that a compatible Gym environment and demonstration are available. For a short run:

```bash
MAX_TIMESTEPS=100000 bash scripts/run_mujoco_ropi_cycle_prior.sh Hopper-v2
```

**Configuration note:** the provided MuJoCo wrapper defaults to `LAMDA1=0.01` and `LAMDA2=0.01`. The paper's reported default setting for MuJoCo uses `lambda1=0.001` and `lambda2=0.001`. To set those two values in the wrapper, use:

```bash
LAMDA1=0.001 LAMDA2=0.001 bash scripts/run_mujoco_ropi_cycle_prior.sh Hopper-v2
```

Matching these two values alone does not guarantee reproduction of the paper's results; demonstration data, seeds, training budgets, software versions, and other settings also matter. See the paper and the training script for the full protocol.

## Outputs and logging

Meta-World outputs are written under `code/MetaWorld_ROPI/exp_ropi/`. MuJoCo outputs are written under `code/MuJoCo_ropi_cycle_prior/`, including its `results/`, `trajs/`, `videos/`, and `timing/` directories. The supplied wrappers disable W&B and evaluation-video saving by default. To inspect available options, refer to the corresponding Python entry point and wrapper script.

## Citation

If this code is useful in your research, please cite *Soft Order-Preserving Imitation Learning from Observations*, Chenyu Wang, Tingting Long, and Sheng Yue, AAAI 2027. Publication links and final bibliographic details can be added when available.

## License and third-party components

No repository-wide license is included in the supplied archive. External dependencies and any incorporated third-party code may be subject to their own licenses; please consult their respective terms.
