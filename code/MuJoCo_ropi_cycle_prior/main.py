"""MuJoCo training entry point for the ROPI cycle-prior experiments.

The MuJoCo path keeps its release-facing CLI, progress display, and pickle
demo loader separate from the MetaWorld workflow.
"""

import numpy as np
import torch

import math
import gym
import argparse
import os
import sys
import hashlib
import csv
import pickle
import time
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt

import utils
import TD3

import ot
from scipy.spatial.distance import cdist

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROPI_CYCLE_PRIOR_BRANCH = "ropi_cycle_prior"
LOG_ENV = "mujoco"
DEFAULT_MAX_ITER = 20000
SHOW_LOGS = os.environ.get("ROPI_SHOW_LOGS", "").lower() in {"1", "true", "yes", "on"}
TIMING_CSV_FIELDS = [
    "event",
    "total_timesteps",
    "episode_num",
    "elapsed_total_sec",
    "env_interaction_sec",
    "train_env_interaction_sec",
    "eval_env_interaction_sec",
    "other_sec",
    "env_interaction_pct",
]


def format_duration(seconds):
    seconds = int(max(seconds, 0.0))
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return "%d:%02d:%02d" % (hours, minutes, seconds)
    return "%02d:%02d" % (minutes, seconds)


class TrainingProgress:
    """Small dependency-free progress bar for long MuJoCo runs."""

    def __init__(self, total_steps, label="Training", width=32):
        self.total_steps = max(int(total_steps), 0)
        self.scale_total = max(self.total_steps, 1)
        self.label = label
        self.width = width
        self.current = 0
        self.start_time = time.time()
        self.last_draw = 0.0
        self.closed = False
        self.stream = sys.stderr
        self.update(0, force=True)

    def update(self, step, force=False):
        self.current = max(0, int(step))
        if self.total_steps:
            self.current = min(self.current, self.total_steps)
        now = time.time()
        if force or now - self.last_draw >= 0.2 or self.current >= self.total_steps:
            self.last_draw = now
            self.draw()

    def draw(self):
        ratio = 1.0 if self.total_steps == 0 else min(self.current / self.scale_total, 1.0)
        filled = int(round(self.width * ratio))
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.time() - self.start_time
        rate = self.current / max(elapsed, 1e-9)
        eta = 0.0 if rate <= 0.0 or self.total_steps == 0 else (self.total_steps - self.current) / rate
        message = (
            "\r%s: |%s| %6.2f%% %d/%d "
            "[elapsed %s, eta %s, %.1f step/s]"
            % (
                self.label,
                bar,
                ratio * 100.0,
                self.current,
                self.total_steps,
                format_duration(elapsed),
                format_duration(eta),
                rate,
            )
        )
        self.stream.write(message)
        self.stream.flush()

    def close(self):
        if not self.closed:
            self.update(self.current, force=True)
            self.stream.write("\n")
            self.stream.flush()
            self.closed = True


def log_message(message, stage="run", section=None):
    if not SHOW_LOGS:
        return
    if section is not None:
        stage = section
    stage = str(stage).replace(" / ", "_").replace(".", "_").replace(" ", "_")
    print("ROPI | env: %s; stage: %s; %s" % (LOG_ENV, stage, message))


def render_frame(env):
    try:
        frame = env.render(mode="rgb_array")
    except TypeError:
        frame = env.render()
    except Exception as exc:
        log_message("render failed: %s" % (exc,), stage="video_warn")
        return None

    if isinstance(frame, tuple):
        frame = frame[0]
    if frame is None:
        return None

    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.repeat(frame[:, :, None], 3, axis=2)
    if frame.ndim != 3:
        log_message("unsupported rendered frame shape: %s" % (frame.shape,), stage="video_warn")
        return None
    if frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (3, 4):
        frame = np.transpose(frame, (1, 2, 0))
    if frame.shape[-1] == 4:
        frame = frame[:, :, :3]
    if frame.dtype != np.uint8:
        frame_max = frame.max() if frame.size > 0 else 0
        if np.issubdtype(frame.dtype, np.floating) and frame_max <= 1.0:
            frame = frame * 255.0
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


def save_video(frames, video_path, fps):
    if len(frames) == 0:
        log_message("no frames captured; skipped: %s" % video_path, stage="video_warn")
        return
    try:
        try:
            import imageio.v2 as imageio
        except Exception:
            import imageio
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        imageio.mimsave(video_path, frames, fps=fps)
        log_message("saved: %s" % video_path, stage="video")
    except Exception as exc:
        log_message("failed to save: %s; reason: %s" % (video_path, exc), stage="video_warn")


def build_video_path(video_dir, filename, eval_index, step):
    short_id = hashlib.md5(filename.encode("utf-8")).hexdigest()[:8]
    return os.path.join(video_dir, "eval_%04d_step_%d_%s.mp4" % (eval_index, int(step), short_id))


def make_safe_file_name(name, max_len=180):
    if len(name.encode("utf-8")) <= max_len:
        return name
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()[:10]
    suffix = "_%s" % digest
    keep = max_len - len(suffix)
    return name[:keep] + suffix


def _flat_array(value):
    return np.asarray(value, dtype=np.float64).reshape(-1)


class WallClockTimer:
    """Track wall-clock time spent inside environment reset/step calls."""

    def __init__(self, output_dir, prefix="mujoco_ropi_cycle_prior_wall_clock"):
        self.output_dir = os.path.abspath(output_dir)
        self.prefix = prefix
        self.start_time = time.perf_counter()
        self.env_interaction_time = 0.0
        self.train_env_interaction_time = 0.0
        self.eval_env_interaction_time = 0.0
        self.timing_csv_path = os.path.join(self.output_dir, "%s_timing.csv" % self.prefix)
        self.summary_csv_path = os.path.join(self.output_dir, "%s_summary.csv" % self.prefix)
        self._finalized = False
        os.makedirs(self.output_dir, exist_ok=True)

    def elapsed_total_time(self):
        return time.perf_counter() - self.start_time

    def env_interaction_pct(self, elapsed_total):
        return 100.0 * self.env_interaction_time / max(elapsed_total, 1e-9)

    def record_env_interaction(self, split, seconds):
        self.env_interaction_time += seconds
        if split == "eval":
            self.eval_env_interaction_time += seconds
        else:
            self.train_env_interaction_time += seconds

    def timed_reset(self, env, split):
        start = time.perf_counter()
        obs = env.reset()
        self.record_env_interaction(split, time.perf_counter() - start)
        return obs

    def timed_step(self, env, action, split):
        start = time.perf_counter()
        result = env.step(action)
        self.record_env_interaction(split, time.perf_counter() - start)
        return result

    def write_row(self, event, total_timesteps=0, episode_num=0):
        elapsed_total = self.elapsed_total_time()
        other_sec = max(elapsed_total - self.env_interaction_time, 0.0)
        row = {
            "event": event,
            "total_timesteps": int(total_timesteps),
            "episode_num": int(episode_num),
            "elapsed_total_sec": elapsed_total,
            "env_interaction_sec": self.env_interaction_time,
            "train_env_interaction_sec": self.train_env_interaction_time,
            "eval_env_interaction_sec": self.eval_env_interaction_time,
            "other_sec": other_sec,
            "env_interaction_pct": self.env_interaction_pct(elapsed_total),
        }
        write_header = not os.path.exists(self.timing_csv_path)
        with open(self.timing_csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TIMING_CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def write_summary(self, event="final", total_timesteps=0, episode_num=0):
        if self._finalized and event == "final":
            return
        self.write_row(event, total_timesteps=total_timesteps, episode_num=episode_num)
        elapsed_total = self.elapsed_total_time()
        other_sec = max(elapsed_total - self.env_interaction_time, 0.0)
        rows = [
            ("env_interaction", self.env_interaction_time),
            ("train_env_interaction", self.train_env_interaction_time),
            ("eval_env_interaction", self.eval_env_interaction_time),
            ("other", other_sec),
            ("total", elapsed_total),
        ]
        with open(self.summary_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["phase", "seconds", "percent"])
            writer.writeheader()
            for phase, seconds in rows:
                writer.writerow(
                    {
                        "phase": phase,
                        "seconds": seconds,
                        "percent": 100.0 * seconds / max(elapsed_total, 1e-9),
                    }
                )
        log_message(
            "total time: %.3fs; env interaction: %.3fs; timing csv: %s; summary csv: %s"
            % (
                elapsed_total,
                self.env_interaction_time,
                self.timing_csv_path,
                self.summary_csv_path,
            ),
            stage="timing",
        )
        if event == "final":
            self._finalized = True


class EvalEnvCSVLogger:
    """Optional evaluation trace writer for debugging policy rollouts."""

    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.file = None
        self.writer = None

    def _build_header(self, obs_dim, action_dim, next_obs_dim):
        header = [
            "eval_index",
            "global_step",
            "eval_episode",
            "env_step",
            "horizon_remaining",
            "reward_branch",
            "env_reward",
            "done",
        ]
        header += ["obs_%d" % i for i in range(obs_dim)]
        header += ["action_%d" % i for i in range(action_dim)]
        header += ["next_obs_%d" % i for i in range(next_obs_dim)]
        return header

    def _open(self, header):
        csv_dir = os.path.dirname(os.path.abspath(self.csv_path))
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)
        existing_header = None
        if os.path.exists(self.csv_path) and os.path.getsize(self.csv_path) > 0:
            with open(self.csv_path, "r", newline="") as f:
                existing_header = next(csv.reader(f), None)
        if existing_header is not None and existing_header != header:
            raise ValueError(
                "eval_env_csv header mismatch for %s; use a new file for different env dimensions."
                % self.csv_path
            )
        self.file = open(self.csv_path, "a", newline="", buffering=1)
        self.writer = csv.DictWriter(self.file, fieldnames=header)
        if existing_header is None:
            self.writer.writeheader()

    def write_step(
        self,
        eval_index,
        global_step,
        eval_episode,
        env_step,
        horizon_remaining,
        reward_branch,
        obs,
        action,
        next_obs,
        env_reward,
        done,
    ):
        obs = _flat_array(obs)
        action = _flat_array(action)
        next_obs = _flat_array(next_obs)
        if self.writer is None:
            self._open(self._build_header(len(obs), len(action), len(next_obs)))

        row = {
            "eval_index": int(eval_index),
            "global_step": int(global_step),
            "eval_episode": int(eval_episode),
            "env_step": int(env_step),
            "horizon_remaining": int(horizon_remaining),
            "reward_branch": reward_branch,
            "env_reward": float(env_reward),
            "done": int(bool(done)),
        }
        row.update({"obs_%d" % i: float(v) for i, v in enumerate(obs)})
        row.update({"action_%d" % i: float(v) for i, v in enumerate(action)})
        row.update({"next_obs_%d" % i: float(v) for i, v in enumerate(next_obs)})
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


def init_wandb(args, run_name):
    if not args.wandb or args.wandb_mode == "disabled":
        log_message("wandb: disabled", stage="setup")
        return None

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("W&B is enabled by default, but wandb is not installed. Use --no_wandb to disable it.") from exc

    os.makedirs(args.wandb_dir, exist_ok=True)
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_name or run_name,
        config=vars(args),
        mode=args.wandb_mode,
        dir=args.wandb_dir,
    )
    log_message("wandb: enabled; mode: %s; project: %s" % (args.wandb_mode, args.wandb_project), stage="setup")
    return run


def wandb_log(wandb_run, data, step=None):
    if wandb_run is not None:
        wandb_run.log(data, step=step)


def load_expert_demos(experts_path):
    """Load packaged expert demonstrations.

    Current releases store MuJoCo demos as pickle files. The npy fallback is
    kept so older local experiments can still be inspected with this script.
    """
    if experts_path.endswith(".pkl"):
        with open(experts_path, "rb") as f:
            return pickle.load(f)
    return np.load(experts_path, allow_pickle=True)


def resolve_device(device_name, gpu_id):
    if device_name == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if device_name == "cuda":
            raise RuntimeError(
                "CUDA was requested with --device cuda, but torch.cuda.is_available() is False. "
                "Check GPU access and LD_LIBRARY_PATH."
            )
        return torch.device("cpu")
    if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
        raise RuntimeError("Invalid --gpu_id %d; found %d CUDA device(s)." % (gpu_id, torch.cuda.device_count()))
    torch.cuda.set_device(gpu_id)
    return torch.device("cuda:%d" % gpu_id)


def compute_sequence_cost(traj1, traj2, tcot=False, ot_cpu=False, cost_mode="cosine"):
    """Build the pairwise feature cost matrix between two trajectories."""
    n = len(traj1)
    m = len(traj2)
    t_diff = np.zeros((n, m))
    if not ot_cpu:
        traj1_t = torch.as_tensor(traj1, dtype=torch.float32, device=device)
        traj2_t = torch.as_tensor(traj2, dtype=torch.float32, device=device)
        pairwise_dist = torch.cdist(traj1_t, traj2_t).clamp_min(0.0)
        if cost_mode == "sqrt_euclidean":
            M_t = torch.sqrt(pairwise_dist)
        elif cost_mode == "euclidean":
            M_t = pairwise_dist
        elif cost_mode == "sqeuclidean":
            M_t = pairwise_dist.pow(2)
        elif cost_mode == "cosine":
            traj1_norm = traj1_t / traj1_t.norm(dim=1, keepdim=True).clamp_min(1e-12)
            traj2_norm = traj2_t / traj2_t.norm(dim=1, keepdim=True).clamp_min(1e-12)
            M_t = (1.0 - torch.mm(traj1_norm, traj2_norm.t())).clamp_min(0.0)
        else:
            raise ValueError("Unsupported cost_mode: %s" % cost_mode)
        if tcot:
            t1 = torch.arange(n, dtype=torch.float32, device=device) / float(n)
            t2 = torch.arange(m, dtype=torch.float32, device=device) / float(m)
            t_diff_t = torch.abs(t1[:, None] - t2[None, :])
            M_t = M_t * (1. + t_diff_t)
            t_diff = t_diff_t.cpu().numpy()
    else:
        if cost_mode == "sqrt_euclidean":
            M_t = np.sqrt(cdist(traj1, traj2, metric='euclidean'))
        elif cost_mode == "euclidean":
            M_t = cdist(traj1, traj2, metric='euclidean')
        elif cost_mode == "sqeuclidean":
            M_t = cdist(traj1, traj2, metric='sqeuclidean')
        elif cost_mode == "cosine":
            M_t = np.nan_to_num(cdist(traj1, traj2, metric='cosine'), nan=1.0, posinf=1.0, neginf=1.0)
        else:
            raise ValueError("Unsupported cost_mode: %s" % cost_mode)
        if tcot:
            for j in range(n):
                for k in range(m):
                    M_t[j, k] = M_t[j, k]*(1.+abs(j/float(n)-k/float(m)))
                    t_diff[j, k] = abs(j/float(n)-k/float(m))
    return M_t, t_diff


def normalize_ropi_prior(prior, eps=1e-12):
    prior = np.asarray(prior, dtype=np.float64)
    if prior.ndim != 2:
        raise ValueError("ROPI prior must be a 2-D matrix.")
    prior = np.maximum(prior, eps)
    prior_sum = prior.sum()
    if prior_sum <= 0. or not np.isfinite(prior_sum):
        raise ValueError("ROPI prior has invalid mass.")
    return prior / prior_sum


def build_cycle_prior_matrix(n, m, cycle_length, sigma):
    """Build a normalized temporal prior with repeated diagonal bands.

    The repeated bands encode the cyclic phase structure estimated from the
    expert trajectory, instead of favoring only a single monotone diagonal.
    """
    if cycle_length <= 0:
        raise ValueError("Cycle prior period must be positive.")
    if sigma <= 0.:
        raise ValueError("Cycle prior sigma must be positive.")

    cycle_fraction = float(cycle_length) / float(n)
    if cycle_fraction <= 0.:
        raise ValueError("Invalid cycle prior fraction.")

    row_pos = np.arange(1, n + 1, dtype=np.float64) / float(n)
    col_pos = np.arange(1, m + 1, dtype=np.float64) / float(m)
    delta = row_pos[:, None] - col_pos[None, :]
    diagonal_norm = math.sqrt(1. / float(n * n) + 1. / float(m * m))

    max_shift = int(math.ceil(1. / cycle_fraction)) + 1
    prior = np.zeros((n, m), dtype=np.float64)
    for shift in range(-max_shift, max_shift + 1):
        cyc_delta = delta - shift * cycle_fraction
        ell = cyc_delta / diagonal_norm
        prior += np.exp(-np.square(ell) / (2. * sigma * sigma))

    return normalize_ropi_prior(prior)


def estimate_expert_cycle_length(
    state_trajs,
    min_period=20,
    max_period=500,
    peak_fraction=.6,
):
    """Estimate the cycle by the first strong return to the expert initial state.

    Each expert trajectory contributes its first state as the reference.  The
    selected period is the earliest future lag whose normalized state is close
    enough to the best initial-state return observed in the search window.
    """
    state_trajs = np.asarray(state_trajs, dtype=np.float64)
    if state_trajs.ndim != 3:
        raise ValueError("Expert state trajectories must have shape [n_trajs, horizon, state_dim].")

    horizon = state_trajs.shape[1]
    min_period = int(max(2, min_period))
    max_period = int(min(max_period, horizon - 2))
    if min_period >= max_period:
        raise ValueError("Invalid cycle prior period range: [%d, %d]." % (min_period, max_period))

    flat = state_trajs.reshape(-1, state_trajs.shape[-1])
    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True)
    std = np.where(np.isclose(std, 0.), 1., std)
    z = (state_trajs - mean) / std

    lags = np.arange(min_period, max_period + 1, dtype=np.int64)
    initial_state = z[:, 0:1, :]
    candidate_states = z[:, lags, :]
    distances = np.mean(np.square(candidate_states - initial_state), axis=(0, 2))
    similarities = 1. / (1. + distances)

    local_returns = np.where(
        (similarities[1:-1] >= similarities[:-2])
        & (similarities[1:-1] >= similarities[2:])
    )[0] + 1

    best_score = float(np.max(similarities))
    threshold = float(peak_fraction) * best_score
    if len(local_returns) > 0:
        eligible = local_returns[similarities[local_returns] >= threshold]
        if len(eligible) > 0:
            best_idx = int(eligible[0])
        else:
            best_idx = int(local_returns[np.argmax(similarities[local_returns])])
    else:
        eligible = np.where(similarities >= threshold)[0]
        best_idx = int(eligible[0]) if len(eligible) > 0 else int(np.argmax(similarities))

    return int(lags[best_idx]), {
        "cycle_corr": float(similarities[best_idx]),
        "cycle_similarity": float(similarities[best_idx]),
        "cycle_initial_return_distance": float(distances[best_idx]),
        "cycle_min_period": int(min_period),
        "cycle_max_period": int(max_period),
    }


def ropi_log_kernel(cost, lamda1, lamda2, sigma, ot_cpu=False, prior_matrix=None, cyclic_period=None):
    """Return the ROPI log kernel used by the Sinkhorn solver."""
    if lamda1 <= 0.:
        raise ValueError("ROPI lambda_1 must be positive.")
    if lamda2 <= 0.:
        raise ValueError("ROPI lambda_2 must be positive.")
    if prior_matrix is None and sigma <= 0.:
        raise ValueError("ROPI sigma must be positive.")

    n, m = cost.shape
    diagonal_norm = math.sqrt(1. / float(n * n) + 1. / float(m * m))
    log_prior_norm = -math.log(sigma * math.sqrt(2. * math.pi)) if prior_matrix is None else None
    cyclic_fraction = None
    if cyclic_period is not None:
        if cyclic_period <= 0:
            raise ValueError("ROPI cyclic period must be positive.")
        cyclic_fraction = float(cyclic_period) / float(n)
        if cyclic_fraction <= 0.:
            raise ValueError("Invalid ROPI cyclic period fraction.")
        cyclic_max_shift = int(math.ceil(1. / cyclic_fraction)) + 1

    if not ot_cpu:
        dtype = cost.dtype
        row_pos = torch.arange(1, n + 1, dtype=dtype, device=cost.device) / float(n)
        col_pos = torch.arange(1, m + 1, dtype=dtype, device=cost.device) / float(m)
        order_diff = row_pos[:, None] - col_pos[None, :]
        order_distance = order_diff.abs()
        if cyclic_fraction is not None:
            for shift in range(-cyclic_max_shift, cyclic_max_shift + 1):
                order_distance = torch.minimum(order_distance, (order_diff - shift * cyclic_fraction).abs())
        inv_diff_moment = lamda1 / (order_distance.pow(2) + 1.)
        if prior_matrix is None:
            ell = order_diff.abs() / diagonal_norm
            log_prior = log_prior_norm - ell.pow(2) / (2. * sigma * sigma)
        else:
            prior = normalize_ropi_prior(prior_matrix)
            if prior.shape != tuple(cost.shape):
                raise ValueError("ROPI prior shape %s does not match cost shape %s." % (prior.shape, tuple(cost.shape)))
            prior_t = torch.as_tensor(prior, dtype=dtype, device=cost.device)
            log_prior = torch.log(prior_t)
        return log_prior + (inv_diff_moment - cost) / lamda2

    row_pos = np.arange(1, n + 1, dtype=np.float64) / float(n)
    col_pos = np.arange(1, m + 1, dtype=np.float64) / float(m)
    order_diff = row_pos[:, None] - col_pos[None, :]
    order_distance = np.abs(order_diff)
    if cyclic_fraction is not None:
        for shift in range(-cyclic_max_shift, cyclic_max_shift + 1):
            order_distance = np.minimum(order_distance, np.abs(order_diff - shift * cyclic_fraction))
    inv_diff_moment = lamda1 / (np.square(order_distance) + 1.)
    if prior_matrix is None:
        ell = np.abs(order_diff) / diagonal_norm
        log_prior = log_prior_norm - np.square(ell) / (2. * sigma * sigma)
    else:
        prior = normalize_ropi_prior(prior_matrix)
        if prior.shape != tuple(cost.shape):
            raise ValueError("ROPI prior shape %s does not match cost shape %s." % (prior.shape, tuple(cost.shape)))
        log_prior = np.log(prior)
    return log_prior + (inv_diff_moment - cost) / lamda2


def compute_ropi(
    traj1,
    traj2,
    a_ot,
    b_ot,
    lamda1,
    lamda2,
    max_iter,
    sigma=1.,
    tcot=False,
    ot_cpu=False,
    prior_matrix=None,
    cyclic_period=None,
    cost_mode="cosine",
):
    """Compute per-step negative transport cost and the transport plan."""
    M_t, t_diff = compute_sequence_cost(
        traj1,
        traj2,
        tcot=tcot,
        ot_cpu=ot_cpu,
        cost_mode=cost_mode,
    )
    log_kernel = ropi_log_kernel(
        M_t,
        lamda1,
        lamda2,
        sigma,
        ot_cpu=ot_cpu,
        prior_matrix=prior_matrix,
        cyclic_period=cyclic_period,
    )
    ropi_cost = -float(lamda2) * log_kernel
    T = ot.bregman.sinkhorn_log(a_ot, b_ot, ropi_cost, reg=lamda2, numItermax=max_iter, warn=True)

    if not ot_cpu:
        new_neg_ot = -(M_t * T).sum(dim=0).cpu().numpy()
        T = T.cpu().numpy()
    else:
        new_neg_ot = -(M_t * T).sum(axis=0)

    return new_neg_ot, T, t_diff


def compute_transport_reward(
    traj1,
    traj2,
    a_ot,
    b_ot,
    reward_branch,
    lamda1,
    lamda2,
    max_iter,
    ropi_sigma=1.,
    ropi_prior=None,
    cycle_prior_period=None,
    tcot=False,
    ot_cpu=False,
    cost_mode="cosine",
):
    """Dispatch the kept MuJoCo reward branch to the ROPI implementation."""
    if reward_branch != ROPI_CYCLE_PRIOR_BRANCH:
        raise ValueError("Only ropi_cycle_prior is kept in ROPI.")
    if ropi_prior is None:
        raise ValueError("ropi_cycle_prior requires a cycle prior matrix.")
    if cycle_prior_period is None:
        raise ValueError("ropi_cycle_prior requires cycle_prior_period.")
    return compute_ropi(
        traj1,
        traj2,
        a_ot,
        b_ot,
        lamda1,
        lamda2,
        max_iter,
        sigma=ropi_sigma,
        tcot=tcot,
        ot_cpu=ot_cpu,
        prior_matrix=ropi_prior,
        cyclic_period=cycle_prior_period,
        cost_mode=cost_mode,
    )


def compute_ropi_regularizer_metrics(T, prior_matrix, cyclic_period=None, eps=1e-12):
    """Summarize how the learned transport plan aligns with the cycle prior."""
    T = np.asarray(T, dtype=np.float64)
    prior = normalize_ropi_prior(prior_matrix, eps=eps)
    if prior.shape != T.shape:
        raise ValueError("ROPI prior shape %s does not match transport shape %s." % (prior.shape, T.shape))

    n, m = T.shape
    row_pos = np.arange(1, n + 1, dtype=np.float64) / float(n)
    col_pos = np.arange(1, m + 1, dtype=np.float64) / float(m)
    order_diff = row_pos[:, None] - col_pos[None, :]
    order_distance = np.abs(order_diff)
    if cyclic_period is not None:
        if cyclic_period <= 0:
            raise ValueError("ROPI cyclic period must be positive.")
        cyclic_fraction = float(cyclic_period) / float(n)
        cyclic_max_shift = int(math.ceil(1. / cyclic_fraction)) + 1
        for shift in range(-cyclic_max_shift, cyclic_max_shift + 1):
            order_distance = np.minimum(order_distance, np.abs(order_diff - shift * cyclic_fraction))

    info_term = float(np.sum(T * (1. / (np.square(order_distance) + 1.))))
    positive = T > eps
    kl_term = float(np.sum(T[positive] * (np.log(T[positive]) - np.log(prior[positive]))))
    return {
        "kl": kl_term,
        "i_t": info_term,
    }


def evaluate_policy(
    policy,
    expert_dataset,
    demo_traj,
    filename,
    j,
    lamda1,
    lamda2=.01,
    reward_branch=ROPI_CYCLE_PRIOR_BRANCH,
    eval_episodes=10,
    ot_cpu=True,
    use_time_index=False,
    collect_traj=False,
    video_path=None,
    video_fps=30,
    ropi_sigma=1.,
    ropi_prior=None,
    cycle_prior_period=None,
    eval_index=0,
    eval_env_csv=None,
    timer=None,
):
    """Run policy evaluation and optionally score trajectories with ROPI."""
    avg_reward = 0.
    avg_neg_dist = 0.
    trajs = []
    csv_logger = EvalEnvCSVLogger(eval_env_csv) if eval_env_csv else None
    if expert_dataset is not None:
        if not ot_cpu:
            a_ot, b_ot = torch.ones((len(demo_traj),)) / len(demo_traj), torch.ones((len(demo_traj),)) / len(demo_traj)  # uniform distribution on samples
            a_ot = a_ot.to(device)
            b_ot = b_ot.to(device)
        else:
            a_ot, b_ot = np.ones((len(demo_traj),)) / len(demo_traj), np.ones((len(demo_traj),)) / len(demo_traj)  # uniform distribution on samples

    for eval_ep in range(eval_episodes):
        obs = timer.timed_reset(env, "eval") if timer is not None else env.reset()
        video_frames = []
        record_video = video_path is not None and eval_ep == 0
        if record_video:
            frame = render_frame(env)
            if frame is not None:
                video_frames.append(frame)
        if expert_dataset is not None:
            obs_normed = expert_dataset.normz(obs)
        else:
            obs_normed = obs
        traj = []
        snsra = []
        done = False
        i = 0
        ep_rwd = 0.
        while i!=env._max_episode_steps:
            t_to_horizon = env._max_episode_steps - i
            action = policy.select_action(np.array(obs), t_to_horizon)
            if timer is not None:
                new_obs, reward, done, _ = timer.timed_step(env, action, "eval")
            else:
                new_obs, reward, done, _ = env.step(action)
            env_reward = reward
            if csv_logger is not None:
                csv_logger.write_step(
                    eval_index,
                    j,
                    eval_ep,
                    i,
                    t_to_horizon,
                    reward_branch,
                    obs,
                    action,
                    new_obs,
                    env_reward,
                    done,
                )
            if record_video:
                frame = render_frame(env)
                if frame is not None:
                    video_frames.append(frame)
            snsra.append([obs, action, new_obs, reward])
            if expert_dataset is not None:
                new_obs_normed = expert_dataset.normz(new_obs)
                action_normed = expert_dataset.normz(action, diff=True)
            else:
                new_obs_normed = new_obs
                action_normed = action
            obs_normed_t = obs_normed
            new_obs_normed_t = new_obs_normed
            if use_time_index:
                t = (t_to_horizon)/env._max_episode_steps
                t_next = (t_to_horizon - 1.)/env._max_episode_steps
                obs_normed_t = np.concatenate((obs_normed, [2.*t]), 0)
                new_obs_normed_t = np.concatenate((new_obs_normed, [2.*t_next]), 0)
            if state_action:
                traj.append(np.concatenate((obs_normed_t, action_normed), -1))
            else:
                traj.append(np.concatenate((obs_normed_t, new_obs_normed_t), -1))
            if done: reward *= 0.
            avg_reward += reward
            i+=1
            ep_rwd += reward
            obs = new_obs
            obs_normed = new_obs_normed
        if record_video:
            save_video(video_frames, video_path, video_fps)
        trajs.append(snsra)
        if state_action:
            traj_np = np.array(traj).reshape((-1, state_dim+action_dim)) if not use_time_index else np.array(traj).reshape((-1, state_dim+action_dim+2))
        else:
            traj_np = np.array(traj).reshape((-1, 2*state_dim)) if not use_time_index else np.array(traj).reshape((-1, 2*state_dim+2))
        if demo_traj is not None:
            new_neg_ot, T, _ = compute_transport_reward(
                demo_traj,
                traj_np,
                a_ot,
                b_ot,
                reward_branch,
                lamda1,
                lamda2,
                max_iter,
                ropi_sigma=ropi_sigma,
                ropi_prior=ropi_prior,
                cycle_prior_period=cycle_prior_period,
                ot_cpu=ot_cpu,
                tcot=args.use_tcot,
            )
            avg_neg_dist += new_neg_ot.sum()
        else:
            avg_neg_dist += 0.
    avg_reward /= eval_episodes
    avg_neg_dist /= eval_episodes

    if collect_traj:
        np.save('./trajs/'+file_name+'.npy', np.array(trajs, dtype=object))
    if csv_logger is not None:
        csv_logger.close()
    log_message(
        "step %d; eval %d; episodes %d; return %.2f"
        % (j, eval_index, eval_episodes, avg_reward),
        stage="eval",
    )
    return avg_reward, avg_neg_dist


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_name", default="TD3")                    # Policy name
    parser.add_argument("--env_name", default="FetchPickAndPlaceDense-v1")            # OpenAI gym environment name
    parser.add_argument("--seed", default=0, type=int)                    # Sets Gym, PyTorch and Numpy seeds
    parser.add_argument("--start_timesteps", default=10e3, type=int)        # How many time steps purely random policy is run for
    parser.add_argument("--eval_freq", default=5e3, type=float)            # How often (time steps) we evaluate
    parser.add_argument("--max_timesteps", default=1e6, type=float)        # Max time steps to run environment for
    parser.add_argument("--save_models", action="store_true")            # Whether or not models are saved
    parser.add_argument("--expl_noise", default=0.4, type=float)        # Std of Gaussian exploration noise
    parser.add_argument("--batch_size", default=512, type=int)            # Batch size for both actor and critic
    parser.add_argument("--discount", default=0.90, type=float)            # Discount factor
    parser.add_argument("--n_demos", default=1, type=int)
    parser.add_argument("--tau", default=0.0005, type=float)                # Target network update rate
    parser.add_argument("--policy_noise", default=0.2, type=float)        # Noise added to target policy during critic update
    parser.add_argument("--noise_clip", default=0.5, type=float)        # Range to clip target policy noise
    parser.add_argument("--policy_freq", default=2, type=int)            # Frequency of delayed policy updates
    parser.add_argument("--experts_path", default="../../data/mujoco_expert_trajectories/HalfCheetah-v2/expert_demos.pkl")
    parser.add_argument("--actor_lr", default=1e-4, type=float)
    parser.add_argument("--critic_lr", default=1e-4, type=float)
    parser.add_argument("--lamda1", default=.01, type=float)
    parser.add_argument("--lamda2", default=.01, type=float)
    parser.add_argument("--delta", default=0.1, type=float)
    parser.add_argument("--actor_clip", default=40., type=float)
    parser.add_argument("--critic_clip", default=100., type=float)
    parser.add_argument("--max_iter", default=DEFAULT_MAX_ITER, type=int)
    parser.add_argument("--pol_updates", default=1000, type=int)
    parser.add_argument("--normalize", action="store_true")            # Whether or not models are saved
    parser.add_argument("--ot_cpu", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--gpu_id", default=0, type=int)
    parser.add_argument("--use_match", action="store_true")
    parser.add_argument("--aug_time", action="store_true")
    parser.add_argument("--use_time_index", action="store_true")
    parser.add_argument("--reward_scale", default=5., type=float)
    parser.add_argument("--std_clip", default=.01, type=float)
    parser.add_argument("--clip_state", default=False, action="store_true")
    parser.add_argument("--use_tcot", default=False, action="store_true")
    parser.add_argument("--dummy_bool", default=False, action="store_true")
    parser.add_argument("--state_action", default=False, action="store_true")
    parser.add_argument("--save_video", action="store_true", default=False)
    parser.add_argument("--no_save_video", action="store_false", dest="save_video")
    parser.add_argument("--save_video_every_eval", default=2, type=int)
    parser.add_argument("--video_dir", default="./videos")
    parser.add_argument("--video_fps", default=30, type=int)
    parser.add_argument(
        "--timing_dir",
        default="./timing",
        help="Directory for MuJoCo ROPI cycle-prior wall-clock timing CSV files.",
    )
    parser.add_argument(
        "--timing_prefix",
        default="mujoco_ropi_cycle_prior_wall_clock",
        help="Prefix for timing CSV files.",
    )
    parser.add_argument(
        "--eval_env_csv",
        default=None,
        help="Optional CSV path. If set, append every evaluation environment step to this file.",
    )
    parser.add_argument("--no_wandb", action="store_false", dest="wandb", help="Disable W&B logging.")
    parser.add_argument(
        "--wandb_mode",
        choices=["online", "offline", "disabled"],
        default=os.environ.get("WANDB_MODE", "online"),
        help="W&B mode. Defaults to WANDB_MODE or online.",
    )
    parser.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "mujoco-ropi-cycle-prior"))
    parser.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb_name", default=None)
    parser.add_argument("--wandb_dir", default=os.environ.get("WANDB_DIR", "./wandb"))
    parser.add_argument(
        "--reward_branch",
        choices=[ROPI_CYCLE_PRIOR_BRANCH],
        default=ROPI_CYCLE_PRIOR_BRANCH,
        help="Only ropi_cycle_prior is kept in ROPI.",
    )
    parser.add_argument(
        "--ropi_sigma",
        default=1.,
        type=float,
        help="Prior bandwidth sigma for the ROPI cycle-prior branch.",
    )
    parser.add_argument(
        "--cycle_prior_period",
        default=0,
        type=int,
        help="For ropi_cycle_prior, expert cycle length in steps. If <= 0, estimate it from the first expert-state return.",
    )
    parser.add_argument(
        "--cycle_prior_min_period",
        default=20,
        type=int,
        help="Minimum lag considered when automatically estimating the expert cycle length.",
    )
    parser.add_argument(
        "--cycle_prior_max_period",
        default=500,
        type=int,
        help="Maximum lag considered when automatically estimating the expert cycle length.",
    )
    parser.add_argument(
        "--cycle_prior_peak_fraction",
        default=.6,
        type=float,
        help="Use the earliest initial-state return with similarity at least this fraction of the best return.",
    )
    parser.set_defaults(wandb=True)


    args = parser.parse_args()
    timer = WallClockTimer(args.timing_dir, prefix=args.timing_prefix)
    if args.reward_branch != ROPI_CYCLE_PRIOR_BRANCH:
        raise ValueError("Only ropi_cycle_prior is kept in ROPI.")
    if args.ropi_sigma <= 0.:
        raise ValueError("--ropi_sigma must be positive.")
    if args.cycle_prior_min_period < 2:
        raise ValueError("--cycle_prior_min_period must be at least 2.")
    if args.cycle_prior_max_period <= args.cycle_prior_min_period:
        raise ValueError("--cycle_prior_max_period must be larger than --cycle_prior_min_period.")
    if args.cycle_prior_peak_fraction <= 0.:
        raise ValueError("--cycle_prior_peak_fraction must be positive.")
    if args.lamda1 <= 0. or args.lamda2 <= 0.:
        raise ValueError("--lamda1 and --lamda2 must be positive.")
    device = resolve_device(args.device, args.gpu_id)
    TD3.device = device

    period_name = str(args.cycle_prior_period) if args.cycle_prior_period > 0 else "auto"
    file_name = (
        "mujoco_ropi_cycle_prior_%s_demos%s_iter%s_lam%s_lam2%s_period%s_sigma%s_seed%s"
        % (
            args.env_name,
            str(args.n_demos),
            str(args.max_iter),
            str(args.lamda1),
            str(args.lamda2),
            period_name,
            str(args.ropi_sigma),
            str(args.seed),
        )
    )
    wandb_run_name = file_name
    file_name = make_safe_file_name(file_name)
    log_message("run name: %s" % (file_name), stage="setup")
    if file_name != wandb_run_name:
        log_message("full run name: %s" % (wandb_run_name), stage="setup")
    log_message("device: %s" % (device), stage="setup")
    if device.type == "cuda":
        log_message("gpu: %s" % (torch.cuda.get_device_name(device.index)), stage="setup")
    log_message("suite: mujoco; task: %s" % (args.env_name), stage="setup")
    log_message("imitation reward: %s" % (args.reward_branch), stage="setup")
    period_text = str(args.cycle_prior_period) if args.cycle_prior_period > 0 else "auto"
    log_message(
        "ROPI hparams: lambda1 %s; lambda2 %s; sigma %s; cycle period %s"
        % (
            str(args.lamda1),
            str(args.lamda2),
            str(args.ropi_sigma),
            period_text,
        ),
        stage="setup",
    )
    log_message(
        "wandb requested: %s; mode: %s; project: %s"
        % (args.wandb, args.wandb_mode, args.wandb_project),
        stage="setup",
    )
    log_message(
        "video: %s; every eval: %d; dir: %s"
        % (args.save_video, args.save_video_every_eval, args.video_dir),
        stage="setup",
    )

    if not os.path.exists("./results"):
        os.makedirs("./results")
    if not os.path.exists("./trajs"):
        os.makedirs("./trajs")
    if args.save_video and not os.path.exists(args.video_dir):
        os.makedirs(args.video_dir)
    if args.save_models and not os.path.exists("./pytorch_models"):
        os.makedirs("./pytorch_models")
    wandb_run = init_wandb(args, wandb_run_name)

    n_demos = args.n_demos

    ot_cpu = args.ot_cpu
    use_time_index = args.use_time_index
    state_action = args.state_action

    # Expert demos are stored as arrays of [state, action, reward, next_state].
    # The reward branch compares either state-next_state or state-action pairs.
    demos = load_expert_demos(args.experts_path)

    demo_states_by_path = np.stack([np.stack(demos[i][:, 0]) for i in range(n_demos)])
    demo_state = np.vstack(demo_states_by_path)
    if state_action:
        demo_next_state = np.vstack([np.stack(demos[i][:, 1]) for i in range(n_demos)])
    else:
        demo_next_state = np.vstack([np.stack(demos[i][:, 3]) for i in range(n_demos)])
    demo_traj = np.concatenate((demo_state, demo_next_state), -1)


    env = gym.make(args.env_name)

    # Just for robotics environments
    env_max_episode_steps = env._max_episode_steps
    ropi_cycle_prior_branch = True
    cycle_prior_period = None
    cycle_prior_metrics = {}
    cycle_prior_matrix = None
    if ropi_cycle_prior_branch:
        # A provided period is used directly; otherwise estimate the dominant
        # cycle length from the first strong return to the expert initial state.
        if args.cycle_prior_period > 0:
            cycle_prior_period = int(args.cycle_prior_period)
            cycle_prior_metrics = {
                "cycle_corr": 0.,
                "cycle_similarity": 0.,
                "cycle_initial_return_distance": 0.,
                "cycle_min_period": int(args.cycle_prior_min_period),
                "cycle_max_period": int(args.cycle_prior_max_period),
            }
        else:
            cycle_prior_period, cycle_prior_metrics = estimate_expert_cycle_length(
                demo_states_by_path,
                min_period=args.cycle_prior_min_period,
                max_period=min(args.cycle_prior_max_period, env_max_episode_steps - 2),
                peak_fraction=args.cycle_prior_peak_fraction,
            )
        if cycle_prior_period >= env_max_episode_steps:
            raise ValueError(
                "Estimated/provided cycle period %d must be smaller than episode horizon %d."
                % (cycle_prior_period, env_max_episode_steps)
            )
        log_message(
            "cycle period: %d; initial-return similarity: %.4f; distance: %.4f; search: [%d,%d]"
            % (
                cycle_prior_period,
                cycle_prior_metrics.get("cycle_similarity", cycle_prior_metrics.get("cycle_corr", 0.)),
                cycle_prior_metrics.get("cycle_initial_return_distance", 0.),
                cycle_prior_metrics.get("cycle_min_period", args.cycle_prior_min_period),
                cycle_prior_metrics.get("cycle_max_period", args.cycle_prior_max_period),
            ),
            stage="setup",
        )
        wandb_log(
            wandb_run,
            {
                "reward/cycle_prior_period": int(cycle_prior_period),
                "reward/cycle_prior_corr": cycle_prior_metrics.get("cycle_corr", 0.),
                "reward/cycle_prior_similarity": cycle_prior_metrics.get("cycle_similarity", 0.),
                "reward/cycle_initial_return_distance": cycle_prior_metrics.get("cycle_initial_return_distance", 0.),
                "time/total_timesteps": 0,
            },
            step=0,
        )

    lamda1 = args.lamda1
    lamda2 = args.lamda2
    max_iter = args.max_iter
    transport_reward_branch = ROPI_CYCLE_PRIOR_BRANCH
    # Set seeds
    env.seed(args.seed)
    env.action_space.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])



    demo_traj = np.concatenate((demo_state, demo_next_state), -1)
    kwargs = {
        "state_dim": state_dim,
        "action_dim": action_dim,
        "max_action": max_action,
        "discount": args.discount,
        "tau": args.tau,
    }

    # Initialize policy
    if args.policy_name == "TD3":
        # Target policy smoothing is scaled wrt the action scale
        kwargs["policy_noise"] = args.policy_noise * max_action
        kwargs["noise_clip"] = args.noise_clip * max_action
        kwargs["policy_freq"] = args.policy_freq
        kwargs["reward_scale"] = args.reward_scale
        kwargs["actor_lr"] = args.actor_lr
        kwargs["critic_lr"] = args.critic_lr
        kwargs["use_match"] = args.use_match
        kwargs["args"] = args

        policy = TD3.TD3(**kwargs)

    replay_buffer = utils.ReplayBuffer(state_dim, action_dim, 1, device=device)
    temp_buffer = utils.ReplayBuffer(state_dim, action_dim, 1, device=device)
    expert_dataset = None

    # Evaluate the untrained policy once so all result arrays start at step 0.
    initial_eval = evaluate_policy(
        policy,
        None,
        None,
        file_name,
        0,
        lamda1,
        lamda2=lamda2,
        reward_branch=transport_reward_branch,
        use_time_index=use_time_index,
        ot_cpu=ot_cpu,
        ropi_sigma=args.ropi_sigma,
        eval_index=0,
        eval_env_csv=args.eval_env_csv,
        timer=timer,
    )
    evaluations = [initial_eval]
    wandb_log(
        wandb_run,
        {
            "eval/avg_reward": initial_eval[0],
            "eval/avg_neg_ot": initial_eval[1],
            "eval/index": 0,
            "time/total_timesteps": 0,
            "time/elapsed_total_sec": timer.elapsed_total_time(),
            "time/env_interaction_sec": timer.env_interaction_time,
        },
        step=0,
    )
    timer.write_row("initial_eval", total_timesteps=0, episode_num=0)
    evaluation_count = 0

    total_timesteps = 0
    timesteps_since_eval = 0
    episode_num = 0
    done = True
    cur_traj = []

    first = True
    done_bool = True
    episode_reward_branch = transport_reward_branch
    episode_ropi_metrics = None
    progress_bar = TrainingProgress(int(args.max_timesteps), label="MuJoCo %s" % args.env_name)


    while total_timesteps < args.max_timesteps:
        if done_bool:
            episode_ropi_metrics = None
            if not first and len(cur_traj)==len(demo_traj):
                # At episode end, compute ROPI rewards for the just-collected
                # trajectory and move its relabeled transitions into replay.
                tb_ptr = temp_buffer.ptr
                rb_ptr = replay_buffer.ptr
                demo_traj = demo_trajs[0]
                new_neg_ot, T, _ = compute_transport_reward(
                    demo_traj,
                    cur_traj_np,
                    a_ot,
                    b_ot,
                    episode_reward_branch,
                    lamda1,
                    lamda2,
                    max_iter,
                    ropi_sigma=args.ropi_sigma,
                    ropi_prior=cycle_prior_matrix,
                    cycle_prior_period=cycle_prior_period,
                    tcot=args.use_tcot,
                    ot_cpu=ot_cpu,
                )
                episode_ropi_metrics = compute_ropi_regularizer_metrics(
                    T,
                    cycle_prior_matrix,
                    cyclic_period=cycle_prior_period,
                )
                matching = T.argmax(axis=0)

                for i in range(tb_ptr-rb_ptr):
                    s, a, ns, r, d, t, _ = temp_buffer.sample(1, rb_ptr+i)
                    replay_buffer.add(
                        s.cpu().numpy(),
                        a.cpu().numpy(),
                        ns.cpu().numpy(),
                        new_neg_ot[i],
                        d.cpu().numpy(),
                        t.cpu().numpy(),
                        matching[i],
                    )
                episode_fake_reward += new_neg_ot.sum()

            train_updates = 0
            if total_timesteps > args.start_timesteps and not first:

                ptr = replay_buffer.ptr
                s_rb = replay_buffer.state[:ptr]

                if args.policy_name == "TD3":
                    policy.train(replay_buffer, args.batch_size, iterations=args.pol_updates)
                else:
                    policy.train(replay_buffer, args.batch_size, iterations=args.pol_updates)
                train_updates = args.pol_updates
            if total_timesteps != 0:
                ropi_kl = float("nan")
                ropi_i_t = float("nan")
                if episode_reward_branch == ROPI_CYCLE_PRIOR_BRANCH:
                    if episode_ropi_metrics is not None:
                        ropi_kl = episode_ropi_metrics["kl"]
                        ropi_i_t = episode_ropi_metrics["i_t"]
                log_message(
                    (
                        "episode %d | step %d/%d; episode steps %d; replay %d; "
                        "updates %d; env return %.2f; imitation return %.2f; "
                        "reward branch %s; ROPI KL %.8f; ROPI I(T) %.8f"
                    )
                    % (
                        episode_num,
                        total_timesteps,
                        int(args.max_timesteps),
                        episode_timesteps,
                        replay_buffer.size,
                        train_updates,
                        episode_reward,
                        episode_fake_reward,
                        episode_reward_branch,
                        ropi_kl,
                        ropi_i_t,
                    ),
                    stage="train",
                )
                episode_log = {
                    "rollout/episode_reward": episode_reward,
                    "rollout/episode_fake_reward": episode_fake_reward,
                    "rollout/episode_timesteps": episode_timesteps,
                    "reward/branch_is_ropi_cycle_prior": int(episode_reward_branch == ROPI_CYCLE_PRIOR_BRANCH),
                    "reward/cycle_prior_period": int(cycle_prior_period) if cycle_prior_period is not None else 0,
                    "train/replay_buffer_size": replay_buffer.size,
                    "time/episode": episode_num,
                    "time/total_timesteps": total_timesteps,
                }
                if episode_ropi_metrics is not None:
                    episode_log.update(
                        {
                            "reward/ropi_kl_t_prior": episode_ropi_metrics["kl"],
                            "reward/ropi_i_t": episode_ropi_metrics["i_t"],
                        }
                    )
                wandb_log(wandb_run, episode_log, step=total_timesteps)
                timer.write_row("train", total_timesteps=total_timesteps, episode_num=episode_num)
            # Evaluate episode
            if timesteps_since_eval >= args.eval_freq:
                timesteps_since_eval %= args.eval_freq
                evaluation_count += 1
                video_path = None
                if args.save_video and args.save_video_every_eval > 0 and evaluation_count % args.save_video_every_eval == 0:
                    video_path = build_video_path(args.video_dir, file_name, evaluation_count, total_timesteps)
                eval_reward_branch = ROPI_CYCLE_PRIOR_BRANCH
                if not first:
                    eval_result = evaluate_policy(
                        policy,
                        expert_dataset,
                        demo_trajs[0],
                        file_name,
                        total_timesteps,
                        lamda1,
                        lamda2=lamda2,
                        reward_branch=eval_reward_branch,
                        use_time_index=use_time_index,
                        ot_cpu=ot_cpu,
                        video_path=video_path,
                        video_fps=args.video_fps,
                        ropi_sigma=args.ropi_sigma,
                        ropi_prior=cycle_prior_matrix,
                        cycle_prior_period=cycle_prior_period,
                        eval_index=evaluation_count,
                        eval_env_csv=args.eval_env_csv,
                        timer=timer,
                    )
                else:
                    eval_result = evaluate_policy(
                        policy,
                        None,
                        None,
                        file_name,
                        total_timesteps,
                        lamda1,
                        lamda2=lamda2,
                        reward_branch=eval_reward_branch,
                        use_time_index=use_time_index,
                        ot_cpu=ot_cpu,
                        video_path=video_path,
                        video_fps=args.video_fps,
                        ropi_sigma=args.ropi_sigma,
                        ropi_prior=cycle_prior_matrix,
                        cycle_prior_period=cycle_prior_period,
                        eval_index=evaluation_count,
                        eval_env_csv=args.eval_env_csv,
                        timer=timer,
                    )
                evaluations.append(eval_result)
                wandb_log(
                    wandb_run,
                    {
                        "eval/avg_reward": eval_result[0],
                        "eval/avg_neg_ot": eval_result[1],
                        "eval/index": evaluation_count,
                        "time/total_timesteps": total_timesteps,
                        "time/elapsed_total_sec": timer.elapsed_total_time(),
                        "time/env_interaction_sec": timer.env_interaction_time,
                    },
                    step=total_timesteps,
                )
                timer.write_row("eval", total_timesteps=total_timesteps, episode_num=episode_num)
                if args.save_models: policy.save(file_name, directory="./pytorch_models")
                np.save("./results/%s" % (file_name), evaluations)

            # Reset environment
            obs = timer.timed_reset(env, "train")
            done = False
            episode_reward = 0
            episode_fake_reward = 0
            episode_timesteps = 0
            episode_num += 1
            if not first:
                obs_normed = expert_dataset.normz(obs)
            else:
                obs_normed = obs

            episode_reward_branch = ROPI_CYCLE_PRIOR_BRANCH

            cur_traj = []

            if first:
                neg_ot = 0.
            fake_reward = neg_ot

        t_to_horizon = env._max_episode_steps - episode_timesteps
        # Select action randomly or according to policy
        if total_timesteps < args.start_timesteps:
            action = env.action_space.sample()
        else:
            if first:
                # The first non-random policy step initializes normalization
                # and relabels the warm-up replay trajectories with ROPI.
                ptr = replay_buffer.ptr
                s_rb = replay_buffer.state[:ptr]
                ns_rb = replay_buffer.next_state[:ptr]
                a_rb = replay_buffer.action[:ptr]
                r_rb = replay_buffer.reward[:ptr]

                n_trajs = int(ptr/env._max_episode_steps)

                rb_sar = np.hstack((s_rb, a_rb, r_rb, ns_rb))
                rb_sar = rb_sar.reshape((n_trajs, env._max_episode_steps, -1))
                reshaped_sar = [[[timestep[0:state_dim], timestep[state_dim:state_dim+action_dim], timestep[state_dim+action_dim], timestep[-state_dim:]] for timestep in traj] for traj in rb_sar]
                np_sar = np.array(reshaped_sar, dtype=object)
                combined_eps = np.concatenate((demos[:n_demos].repeat(len(s_rb)//len(demo_state), axis=0), np_sar), axis=0)
                combined_dataset = utils.ExpertDataset(combined_eps, normalize=False)
                expert_dataset = utils.ExpertDataset(demos[:n_demos], normalize=False, clip=args.clip_state)
                expert_dataset.std = np.where(np.isclose(expert_dataset.std, 0.), 1., expert_dataset.std)
                expert_dataset.std = expert_dataset.std.clip(min=args.std_clip)
                demo_state = expert_dataset.normz(demo_state)
                demo_next_state = expert_dataset.normz(demo_next_state, diff=state_action)
                if use_time_index:
                    t = (np.arange(1000, 0, -1)/env._max_episode_steps).reshape((-1, 1))
                    t_next = (np.arange(999, -1, -1)/env._max_episode_steps).reshape((-1, 1))
                    demo_state = np.concatenate((demo_state, 2.*t), -1)
                    demo_next_state = np.concatenate((demo_next_state, 2.*t_next), -1)

                demo_trajs = np.concatenate((demo_state, demo_next_state), -1)
                if state_action:
                    demo_trajs = demo_trajs.reshape((n_demos, env._max_episode_steps, state_dim+action_dim))
                else:
                    demo_trajs = demo_trajs.reshape((n_demos, env._max_episode_steps, 2*state_dim))
                demo_traj = demo_trajs[0]
                if ropi_cycle_prior_branch and cycle_prior_matrix is None:
                    # The cycle prior is constructed after normalization so it
                    # has the exact horizon used by the transport reward.
                    cycle_prior_matrix = build_cycle_prior_matrix(
                        len(demo_traj),
                        len(demo_traj),
                        cycle_prior_period,
                        args.ropi_sigma,
                    )
                    log_message(
                        "cycle prior matrix: shape %s; period %d; mass %.6f"
                        % (cycle_prior_matrix.shape, cycle_prior_period, float(cycle_prior_matrix.sum())),
                        stage="setup",
                    )
                    wandb_log(
                        wandb_run,
                        {
                            "reward/cycle_prior_period": int(cycle_prior_period),
                            "reward/cycle_prior_mass": float(cycle_prior_matrix.sum()),
                            "time/total_timesteps": total_timesteps,
                        },
                        step=total_timesteps,
                    )
                rb_new_rewards = []
                rb_new_matchings = []
                # Reconstruct the rb
                if not ot_cpu:
                    a_ot, b_ot = torch.ones((len(demo_traj),)) / len(demo_traj), torch.ones((len(demo_traj),)) / len(demo_traj)  # uniform distribution on samples
                    a_ot = a_ot.to(device)
                    b_ot = b_ot.to(device)
                else:
                    a_ot, b_ot = np.ones((len(demo_traj),)) / len(demo_traj), np.ones((len(demo_traj),)) / len(demo_traj)  # uniform distribution on samples

                for i in range(ptr):
                    if i%env._max_episode_steps == 0:
                        rb_traj = []
                    s, a, ns, r, d, t, _ = replay_buffer.sample(1, i)
                    s_normed = expert_dataset.normz(s.cpu().numpy())
                    ns_normed = expert_dataset.normz(ns.cpu().numpy())
                    a_normed = expert_dataset.normz(a.cpu().numpy(), diff=True)
                    s_normed_t = s_normed
                    ns_normed_t = ns_normed

                    if use_time_index:
                        t = (env._max_episode_steps - i%env._max_episode_steps)/env._max_episode_steps
                        t_next = (env._max_episode_steps - i%env._max_episode_steps - 1.)/env._max_episode_steps
                        s_normed_t = np.concatenate((s_normed, [2.*t]), 0)
                        ns_normed_t = np.concatenate((ns_normed, [2.*t_next]), 0)

                    if state_action:
                        rb_traj.append(np.concatenate((s_normed_t, a_normed), -1))
                    else:
                        rb_traj.append(np.concatenate((s_normed_t, ns_normed_t), -1))
                    if state_action:
                        rb_traj_np = np.array(rb_traj).reshape((-1, state_dim+action_dim)) if not use_time_index else np.array(rb_traj).reshape((-1, state_dim+action_dim+2))
                    else:
                        rb_traj_np = np.array(rb_traj).reshape((-1, 2*state_dim)) if not use_time_index else np.array(rb_traj).reshape((-1, 2*state_dim+2))
                    if len(rb_traj) == env._max_episode_steps:
                        new_neg_ot, T, _ = compute_transport_reward(
                            demo_traj,
                            rb_traj_np,
                            a_ot,
                            b_ot,
                            transport_reward_branch,
                            lamda1,
                            lamda2,
                            max_iter,
                            ropi_sigma=args.ropi_sigma,
                            ropi_prior=cycle_prior_matrix,
                            cycle_prior_period=cycle_prior_period,
                            tcot=args.use_tcot,
                            ot_cpu=ot_cpu,
                        )
                        matching = T.argmax(axis=0)

                        rb_new_rewards.append(new_neg_ot)
                        rb_new_matchings.append(matching)
                        demo_traj = demo_trajs[0]
                rb_new_rewards = np.vstack(rb_new_rewards)
                rb_new_matchings = np.vstack(rb_new_matchings)
                replay_buffer.match[:replay_buffer.ptr] = np.reshape(rb_new_matchings, (-1, 1))
                replay_buffer.reward[:replay_buffer.ptr] = np.reshape(rb_new_rewards, (-1, 1))

                rdm_mean = np.mean(s_rb, axis=0)
                rdm_std = np.std(s_rb, axis=0)
                rdm_std = np.where(np.isclose(rdm_std, 0.), 1., rdm_std)

                combined_std = combined_dataset.std
                combined_std = np.where(np.isclose(combined_std, 0.), 1., combined_std)
                combined_std = combined_std.clip(min=.33)
                log_message(
                    "state normalization: mean shape %s; std shape %s; std min %.6f; std max %.6f; std mean %.6f"
                    % (
                        rdm_mean.shape,
                        combined_std.shape,
                        float(np.min(combined_std)),
                        float(np.max(combined_std)),
                        float(np.mean(combined_std)),
                    ),
                    stage="train",
                )
                policy.set_mean_std(rdm_mean, combined_std)
                first = False

            action = policy.select_action(np.array(obs), t_to_horizon)
            if args.expl_noise != 0:
                action = (action + np.random.normal(0, args.expl_noise, size=env.action_space.shape[0])).clip(env.action_space.low, env.action_space.high)

        # Perform action
        new_obs, reward, done, _ = timer.timed_step(env, action, "train")
        if done: reward *= 0.
        if not first:
            new_obs_normed = expert_dataset.normz(new_obs)
            action_normed = expert_dataset.normz(action, diff=True)
        else:
            new_obs_normed = new_obs
            action_normed = action
        obs_normed_t = obs_normed
        new_obs_normed_t = new_obs_normed

        if use_time_index:
            t = t_to_horizon/env._max_episode_steps
            t_next = (t_to_horizon-1.)/env._max_episode_steps
            obs_normed_t = np.concatenate((obs_normed, [2.*t]), 0)
            new_obs_normed_t = np.concatenate((new_obs_normed, [2.*t_next]), 0)
        if state_action:
            cur_traj.append(np.concatenate((obs_normed_t, action_normed), -1))
        else:
            cur_traj.append(np.concatenate((obs_normed_t, new_obs_normed_t), -1))
        if state_action:
            cur_traj_np = np.array(cur_traj).reshape((-1, state_dim+action_dim)) if not use_time_index else np.array(cur_traj).reshape((-1, state_dim+action_dim+2))
        else:
            cur_traj_np = np.array(cur_traj).reshape((-1, 2*state_dim)) if not use_time_index else np.array(cur_traj).reshape((-1, 2*state_dim+2))


        # if first:
        new_neg_ot = reward # placeholder
        fake_reward = new_neg_ot
        match_value = -1
        done_bool = float(done) if episode_timesteps == env._max_episode_steps - 1 else 0

        episode_reward += reward

        # Store data in replay buffer
        if not first:
            temp_buffer.add(obs, action, new_obs, fake_reward, done_bool, t_to_horizon, match_value)
        else:
            replay_buffer.add(obs, action, new_obs, fake_reward, done_bool, t_to_horizon, match_value)
            temp_buffer.add(obs, action, new_obs, fake_reward, done_bool, t_to_horizon, match_value)


        obs = new_obs
        obs_normed = new_obs_normed
        neg_ot = new_neg_ot

        total_timesteps += 1
        progress_bar.update(total_timesteps)
        episode_timesteps += 1
        timesteps_since_eval += 1

    # Final evaluation
    evaluation_count += 1
    video_path = None
    if args.save_video and args.save_video_every_eval > 0 and evaluation_count % args.save_video_every_eval == 0:
        video_path = build_video_path(args.video_dir, file_name, evaluation_count, total_timesteps)
    final_reward_branch = ROPI_CYCLE_PRIOR_BRANCH
    final_demo_traj = demo_trajs[0] if expert_dataset is not None else None
    final_eval = evaluate_policy(
        policy,
        expert_dataset,
        final_demo_traj,
        file_name,
        total_timesteps,
        lamda1,
        lamda2=lamda2,
        reward_branch=final_reward_branch,
        use_time_index=use_time_index,
        ot_cpu=ot_cpu,
        collect_traj=True,
        video_path=video_path,
        video_fps=args.video_fps,
        ropi_sigma=args.ropi_sigma,
        ropi_prior=cycle_prior_matrix,
        cycle_prior_period=cycle_prior_period,
        eval_index=evaluation_count,
        eval_env_csv=args.eval_env_csv,
        timer=timer,
    )
    evaluations.append(final_eval)
    wandb_log(
        wandb_run,
        {
            "eval/final_avg_reward": final_eval[0],
            "eval/final_avg_neg_ot": final_eval[1],
            "eval/avg_reward": final_eval[0],
            "eval/avg_neg_ot": final_eval[1],
            "eval/index": evaluation_count,
            "time/total_timesteps": total_timesteps,
            "time/elapsed_total_sec": timer.elapsed_total_time(),
            "time/env_interaction_sec": timer.env_interaction_time,
        },
        step=total_timesteps,
    )
    np.save("./results/%s" % (file_name), evaluations)
    if expert_dataset is not None:
        np.save("./trajs/"+file_name+'_mustd.npy', np.array([expert_dataset.mean, expert_dataset.std]))
    if args.save_models: policy.save("%s" % (file_name), directory="./pytorch_models")
    timer.write_summary("final", total_timesteps=total_timesteps, episode_num=episode_num)
    log_message("training complete", stage="done")
    log_message(
        "final step: %d; final episode: %d; results: ./results/%s.npy"
        % (total_timesteps, episode_num, file_name),
        stage="done",
    )
    progress_bar.close()
    if wandb_run is not None:
        wandb_run.finish()
