# ROPI: Soft Order-Preserving Imitation Learning from Observations

**Chenyu Wang**, **Tingting Long**, **Sheng Yue**  
School of Cyber Science and Technology, Sun Yat-sen University  
AAAI 2027 · Chenyu Wang and Tingting Long contributed equally; Sheng Yue is the corresponding author.

---

## 📝 Abstract

**ROPI** (Relative Order-Preserving Imitation) learns from observation-only expert demonstrations using order-aware optimal transport. It combines an inverse-difference moment and a structured temporal prior to construct imitation rewards, and extends the prior to periodic behaviors. The implementation covers Meta-World manipulation and MuJoCo locomotion tasks.

---

## 🛠️ Installation

Clone the repository and prepare the environments:

```bash
git clone https://github.com/ataraxyyeah/ROPI.git
cd ROPI

# Meta-World
conda env create -f requirements/metaworld_ropi_conda_env.yml
conda activate metaworld_ropi
pip install -r requirements/metaworld_ropi_requirements.txt

# MuJoCo (separate environment)
conda create -n mujoco_ropi_cycle_prior python=3.8
conda activate mujoco_ropi_cycle_prior
pip install -r requirements/mujoco_ropi_cycle_prior_requirements.txt
pip install stable-baselines3==1.8.0  # for MuJoCo demonstration generation
```

The legacy Gym MuJoCo tasks require MuJoCo 2.1 and `mujoco-py`. Set `MUJOCO_PY_MUJOCO_PATH`, `LD_LIBRARY_PATH`, and the rendering backend for your installation. The Meta-World demonstration generator uses `argparse.BooleanOptionalAction` (Python 3.9+), but the supplied Conda environment specifies Python 3.8; resolve this mismatch and verify dependencies before generating demonstrations.

---

## 🚀 Quick Start

Expert demonstrations are not included. Generate demonstrations, or place compatible files in `data/metaworld_expert_demos/<task>/expert_demos.pkl` and `data/mujoco_expert_trajectories/<task>/expert_demos.pkl`.

**Meta-World** — generate a demonstration with a scripted policy and train ROPI:

```bash
conda activate metaworld_ropi
python code/MetaWorld_ROPI/metaworld_generate_expert/generate_demo.py \
  --env_names plate-slide-v2 --num_demos 1 \
  --output_dir data/metaworld_expert_demos
bash scripts/run_metaworld_ropi.sh plate-slide-v2
```

**MuJoCo** — train a PPO policy, collect a demonstration, and train ROPI:

```bash
conda activate mujoco_ropi_cycle_prior
python code/MuJoCo_ropi_cycle_prior/generate_expert_demos.py \
  --env Hopper-v2 --train-steps 1000000 \
  --save-model models/hopper_ppo.zip --num-demos 1
LAMDA1=0.001 LAMDA2=0.001 bash scripts/run_mujoco_ropi_cycle_prior.sh Hopper-v2
```

Alternatively, use `--model models/hopper_ppo.zip --algorithm PPO` instead of `--train-steps` and `--save-model` to collect demonstrations from a compatible pretrained Stable-Baselines3 policy. Inspect the printed returns or set `--min-return`: training for 1 million steps does not guarantee expert performance. Demonstrations collected this way are not necessarily those used in the paper.

The MuJoCo wrapper defaults to `LAMDA1=0.01` and `LAMDA2=0.01`; the command above sets both to the paper's reported MuJoCo value of `0.001`. Other settings and demonstration data also affect reproduction.

---

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wang2027ropi,
  title     = {Soft Order-Preserving Imitation Learning from Observations},
  author    = {Wang, Chenyu and Long, Tingting and Yue, Sheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Final bibliographic details can be updated when the proceedings are published.

