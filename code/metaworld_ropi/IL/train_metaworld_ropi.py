#!/usr/bin/env python3
"""MetaWorld training entry point for the released ROPI code.

This script intentionally uses plain argparse, packaged data paths, and a
quiet progress-bar interface so it reads like a compact release runner.
"""

import argparse
import datetime
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
os.environ.setdefault("MUJOCO_GL", "egl")
_MUJOCO_PATH = "/root/.mujoco/mujoco210"
_MUJOCO_BIN = f"{_MUJOCO_PATH}/bin"
if os.path.isdir(_MUJOCO_BIN):
    os.environ.setdefault("MUJOCO_PY_MUJOCO_PATH", _MUJOCO_PATH)
    _ld_library_path = os.environ.get("LD_LIBRARY_PATH", "")
    _ld_parts = [part for part in _ld_library_path.split(":") if part]
    if _MUJOCO_BIN not in _ld_parts:
        os.environ["LD_LIBRARY_PATH"] = (
            f"{_MUJOCO_BIN}:{_ld_library_path}" if _ld_library_path else _MUJOCO_BIN
        )

import numpy as np
import torch
from dm_env import specs

import utils
from ropi_reward import ROPIRewarder
from agent.ot import OTAgent
from modules.cost_encoder import get_cost_encoder
from replay_buffer import ReplayBufferStorage, load_expert_episodes, make_replay_loader
from video import VideoRecorder


DEFAULT_ROOT_DIR = str(Path(__file__).resolve().parents[1])
LOG_ENV = "metaworld"
SHOW_LOGS = os.environ.get("ROPI_SHOW_LOGS", "").lower() in {"1", "true", "yes", "on"}


def format_duration(seconds: float) -> str:
    seconds = int(max(seconds, 0.0))
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


class TrainingProgress:
    """Small dependency-free progress bar used by the packaged training scripts."""

    def __init__(self, total_steps: int, label: str = "Training", width: int = 32):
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

    def update(self, step: int, force: bool = False):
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
            f"\r{self.label}: |{bar}| {ratio * 100:6.2f}% "
            f"{self.current}/{self.total_steps} "
            f"[elapsed {format_duration(elapsed)}, eta {format_duration(eta)}, {rate:.1f} step/s]"
        )
        self.stream.write(message)
        self.stream.flush()

    def close(self):
        if not self.closed:
            self.update(self.current, force=True)
            self.stream.write("\n")
            self.stream.flush()
            self.closed = True


def log_message(message: str, stage: str = "run", section: str = None):
    """Keep detailed logs opt-in so default runs show only the progress bar."""
    if not SHOW_LOGS:
        return
    if section is not None:
        stage = section
    stage = str(stage).replace(" / ", "_").replace(".", "_").replace(" ", "_")
    print(f"ROPI | env: {LOG_ENV}; stage: {stage}; {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MetaWorld ROPI training entry point"
    )
    parser.add_argument("--root_dir", type=str, default=DEFAULT_ROOT_DIR)
    parser.add_argument("--work_dir", type=str, default=None)

    parser.add_argument("--suite", type=str, choices=["metaworld"], default="metaworld")
    parser.add_argument("--task_name", type=str, default="plate-slide-v2")
    parser.add_argument("--obs_type", type=str, choices=["pixels", "features"], default="pixels")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--frame_stack", type=int, default=3)
    parser.add_argument("--action_repeat", type=int, default=2)
    parser.add_argument("--discount", type=float, default=0.90)

    parser.add_argument("--num_train_frames", type=int, default=2_000_000)
    parser.add_argument("--num_seed_frames", type=int, default=12_000)

    parser.add_argument("--replay_buffer_size", type=int, default=150_000)
    parser.add_argument("--replay_buffer_num_workers", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--nstep", type=int, default=3)
    parser.add_argument("--save_experiences", action="store_true")

    parser.add_argument("--num_demos", type=int, default=1)
    parser.add_argument("--expert_dataset", type=str, default=None)
    parser.add_argument("--expert_traj_batch", type=int, default=1)
    parser.add_argument("--agent_traj_batch", type=int, default=1)

    parser.add_argument(
        "--reward_branch",
        type=str,
        choices=["ropi"],
        default="ropi",
        help="Only the MetaWorld ROPI reward branch is kept in ROPI.",
    )
    parser.add_argument("--lamda1", default=50.0, type=float)
    parser.add_argument("--lamda2", default=0.1, type=float)
    parser.add_argument("--max_iter", default=50, type=int)
    parser.add_argument(
        "--ropi_sigma",
        default=1.0,
        type=float,
        help="Prior bandwidth sigma for the ROPI reward branch.",
    )
    parser.add_argument("--use_tcot", default=False, action="store_true")
    parser.add_argument("--ot_cpu", action="store_true")

    parser.add_argument("--cost_encoder", type=str, default="resnet")
    parser.add_argument("--log_every_outer", type=int, default=1)
    parser.add_argument("--save_snapshot_every_outer", type=int, default=25)
    parser.add_argument("--eval_every_outer", type=int, default=10)
    parser.add_argument("--num_eval_episodes", type=int, default=10)
    parser.add_argument("--save_eval_video", action="store_true", default=False)
    parser.add_argument("--no_save_eval_video", action="store_false", dest="save_eval_video")
    parser.add_argument("--eval_video_fps", type=int, default=20)

    parser.add_argument("--use_wandb", action="store_true", default=True)
    parser.add_argument("--no_wandb", action="store_false", dest="use_wandb")
    parser.add_argument("--wandb_project", type=str, default="metaworld-ropi")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default="ropi")
    parser.add_argument("--wandb_name", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default=os.environ.get("WANDB_MODE", "online"))

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--feature_dim", type=int, default=50)
    parser.add_argument("--critic_target_tau", type=float, default=0.005)
    parser.add_argument("--update_every_steps", type=int, default=2)
    parser.add_argument("--num_expl_steps", type=int, default=2000)
    parser.add_argument("--stddev_schedule", type=str, default="0.1")
    parser.add_argument("--stddev_clip", type=float, default=0.3)
    parser.add_argument("--expl_noise", type=str, default="0.4")
    parser.add_argument("--update_policy_freq", type=int, default=1)
    parser.add_argument("--augment", action="store_true", default=True)

    return parser.parse_args()


def build_work_dir(args: argparse.Namespace) -> Path:
    if args.work_dir is not None:
        work_dir = Path(args.work_dir)
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"metaworld_ropi_{args.task_name}_{args.obs_type}_seed{args.seed}_{stamp}"
        work_dir = Path(args.root_dir) / "exp_ropi" / exp_name
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "buffer").mkdir(parents=True, exist_ok=True)
    return work_dir


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        log_message("CUDA is not available; fallback to CPU", stage="warn")
        return torch.device("cpu")
    return torch.device(device_arg)


def canonicalize_task_name(task_name: str) -> str:
    return str(task_name)


def configure_task_defaults(args: argparse.Namespace):
    args.task_name = canonicalize_task_name(args.task_name)
    args.suite = "metaworld"


def configure_expert_dataset(args: argparse.Namespace):
    # The top-level wrapper normally passes --expert_dataset explicitly. This
    # fallback is kept for direct runs from the MetaWorld code directory.
    if args.expert_dataset is None:
        args.expert_dataset = str(
            Path(args.root_dir) / "IL" / "expert_demos" / args.task_name / "expert_demos.pkl"
        )


def make_env(args: argparse.Namespace, seed: int, eval_env: bool = False):
    del eval_env

    from suite import metaworld

    return metaworld.make(
        name=args.task_name,
        frame_stack=args.frame_stack,
        action_repeat=args.action_repeat,
        seed=seed,
    )


def build_agent(obs_spec, action_spec, args: argparse.Namespace, device: torch.device) -> OTAgent:
    return OTAgent(
        obs_shape=obs_spec[args.obs_type].shape,
        action_shape=action_spec.shape,
        device=device,
        lr=args.lr,
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        critic_target_tau=args.critic_target_tau,
        num_expl_steps=args.num_expl_steps,
        update_every_steps=args.update_every_steps,
        stddev_schedule=args.stddev_schedule,
        stddev_clip=args.stddev_clip,
        use_tb=False,
        augment=args.augment,
        rewards="ropi",
        sinkhorn_rew_scale=1.0,
        update_target_every=10000,
        auto_rew_scale=False,
        auto_rew_scale_factor=1.0,
        suite_name=args.suite,
        name="ot",
        obs_type=args.obs_type,
        update_policy_freq=args.update_policy_freq,
        expl_noise=args.expl_noise,
    )


def load_expert_trajectories(
    expert_dataset: Path,
    obs_type: str,
    num_demos: int,
    action_repeat: int,
) -> List[np.ndarray]:
    """Load and downsample demonstrations to match the environment action repeat."""
    data = load_expert_episodes(expert_dataset)
    trajectories = data.get(obs_type)
    if trajectories is None:
        available = ", ".join(k for k, v in data.items() if v is not None)
        raise ValueError(
            f"Expert dataset {expert_dataset} has no '{obs_type}' trajectories. "
            f"Available observation types: {available or 'none'}"
        )

    selected = []
    for traj in trajectories[:num_demos]:
        downsampled = traj[::action_repeat]
        selected.append(np.asarray(downsampled))

    if len(selected) == 0:
        raise ValueError("No expert trajectory is loaded")
    return selected


def sample_expert_batch(
    expert_trajectories: List[np.ndarray],
    expert_traj_batch: int,
) -> List[np.ndarray]:
    if expert_traj_batch <= 0 or expert_traj_batch >= len(expert_trajectories):
        return expert_trajectories
    return expert_trajectories[:expert_traj_batch]


def collect_one_episode(
    env,
    agent: OTAgent,
    obs_type: str,
    global_step: int,
    seed_steps: int,
    batch_size: int,
    replay_storage: ReplayBufferStorage,
    replay_loader,
    replay_iter_state: Dict[str, object],
    progress_bar: TrainingProgress = None,
) -> Dict:
    """Collect one policy episode and keep the observations needed for ROPI.

    Rewards are assigned only after the whole trajectory is available, because
    ROPI compares complete agent and expert sequences before producing
    per-step imitation rewards.
    """
    time_step = env.reset()
    time_steps = [time_step]
    reward_obs = []

    env_reward = 0.0
    success_trace = []
    episode_len = 0
    update_calls = 0
    update_steps = 0
    update_metrics = {}

    while not time_step.last():
        if global_step >= seed_steps and len(replay_storage) >= batch_size:
            if replay_iter_state["iter"] is None:
                replay_iter_state["iter"] = iter(replay_loader)
            metrics = agent.update(replay_iter_state["iter"], None, global_step)
            update_calls += 1
            if metrics:
                update_steps += 1
                update_metrics = metrics

        with torch.no_grad(), utils.eval_mode(agent):
            action = agent.act(time_step.observation[obs_type], global_step, eval_mode=False)

        time_step = env.step(action)
        time_steps.append(time_step)
        episode_len += 1
        global_step += 1
        if progress_bar is not None:
            progress_bar.update(global_step)

        env_reward += float(time_step.reward)
        success_trace.append(bool(time_step.observation.get("goal_achieved", False)))

        if obs_type == "pixels":
            reward_obs.append(time_step.observation["pixels_large"])
        else:
            reward_obs.append(time_step.observation[obs_type])

    success = float(np.sum(success_trace) > 3) if len(success_trace) > 0 else 0.0
    reward_obs = np.asarray(reward_obs)

    return {
        "time_steps": time_steps,
        "reward_obs": reward_obs,
        "env_reward": env_reward,
        "success": success,
        "episode_len": episode_len,
        "update_calls": update_calls,
        "update_steps": update_steps,
        "update_metrics": update_metrics,
        "next_global_step": global_step,
    }


def add_episode_to_replay(
    replay_storage: ReplayBufferStorage,
    episode: Dict,
    per_step_reward: np.ndarray,
    obs_type: str,
):
    """Insert an episode into replay after replacing env rewards with ROPI rewards."""
    time_steps = episode["time_steps"]
    transitions = len(time_steps) - 1
    if len(per_step_reward) != transitions:
        raise ValueError(
            f"Reward length mismatch: got {len(per_step_reward)}, expected {transitions}"
        )

    for idx, t in enumerate(time_steps):
        t = t._replace(observation=t.observation[obs_type])
        if idx == 0:
            t = t._replace(reward=np.float32(np.nan))
        else:
            t = t._replace(reward=np.float32(per_step_reward[idx - 1]))
        replay_storage.add(t)


def save_snapshot(agent: OTAgent, work_dir: Path, global_step: int, global_episode: int):
    payload = {
        "global_step": global_step,
        "global_episode": global_episode,
    }
    payload.update(agent.save_snapshot())
    snapshot = work_dir / "snapshot.pt"
    with snapshot.open("wb") as f:
        torch.save(payload, f)


def init_wandb(args: argparse.Namespace, work_dir: Path):
    if not args.use_wandb:
        return None
    try:
        import wandb
    except Exception as exc:
        log_message(f"wandb is unavailable; disable logging; reason: {exc}", stage="warn")
        return None

    run_name = args.wandb_name
    if run_name is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"ropi_{args.task_name}_{args.obs_type}_seed{args.seed}_{stamp}"

    try:
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=args.wandb_group,
            name=run_name,
            config=vars(args),
            dir=str(work_dir),
            mode=args.wandb_mode,
        )
    except Exception as exc:
        log_message(f"wandb init failed; disable logging; reason: {exc}", stage="warn")
        return None
    return run


def evaluate_policy(
    eval_env,
    agent: OTAgent,
    args: argparse.Namespace,
    global_step: int,
    video_recorder: VideoRecorder,
) -> Dict[str, float]:
    """Run evaluation episodes using the environment reward and success signal."""
    episode_returns = []
    success_list = []
    episode_lengths = []

    for eval_ep in range(args.num_eval_episodes):
        time_step = eval_env.reset()
        video_enabled = bool(args.save_eval_video and eval_ep == 0)
        video_recorder.init(eval_env, enabled=video_enabled)

        ep_return = 0.0
        ep_len = 0
        success_trace = []
        while not time_step.last():
            with torch.no_grad(), utils.eval_mode(agent):
                action = agent.act(
                    time_step.observation[args.obs_type], global_step, eval_mode=True
                )
            time_step = eval_env.step(action)
            video_recorder.record(eval_env)
            ep_return += float(time_step.reward)
            ep_len += 1
            success_trace.append(bool(time_step.observation.get("goal_achieved", False)))

        if video_enabled:
            video_recorder.save(f"eval_{global_step}.mp4")

        success = float(np.sum(success_trace) > 3) if len(success_trace) > 0 else 0.0
        episode_returns.append(ep_return)
        success_list.append(success)
        episode_lengths.append(ep_len)

    return {
        "eval_episode_return": float(np.mean(episode_returns)),
        "eval_success": float(np.mean(success_list)),
        "eval_episode_length": float(np.mean(episode_lengths)),
    }


def main():
    """Train MetaWorld ROPI with outer-loop trajectory reward relabeling."""
    args = parse_args()
    configure_task_defaults(args)
    configure_expert_dataset(args)

    work_dir = build_work_dir(args)
    device = resolve_device(args.device)
    torch.backends.cudnn.benchmark = True

    utils.set_seed_everywhere(args.seed)
    wandb_run = init_wandb(args, work_dir)

    log_message(f"work dir: {work_dir}", stage="setup")
    log_message(f"device: {device}", stage="setup")
    log_message(f"suite: {args.suite}; task: {args.task_name}", stage="setup")
    log_message(f"wandb: {'enabled' if wandb_run is not None else 'disabled'}", stage="setup")

    env, env_horizon = make_env(args, seed=args.seed)
    eval_env, _ = make_env(args, seed=args.seed + 1000, eval_env=True)
    log_message(f"env horizon: {env_horizon}; action repeat: {args.action_repeat}", stage="setup")

    obs_spec = env.observation_spec()
    action_spec = env.action_spec()
    agent = build_agent(obs_spec, action_spec, args, device)

    expert_trajectories = load_expert_trajectories(
        expert_dataset=Path(args.expert_dataset),
        obs_type=args.obs_type,
        num_demos=args.num_demos,
        action_repeat=args.action_repeat,
    )
    log_message(
        f"expert data: demos {len(expert_trajectories)}; source {args.expert_dataset}",
        stage="setup",
    )

    cost_encoder = get_cost_encoder(args.cost_encoder, device) if args.obs_type == "pixels" else None
    rewarder = ROPIRewarder(
        device=device,
        obs_type=args.obs_type,
        lamda1=args.lamda1,
        lamda2=args.lamda2,
        max_iter=args.max_iter,
        ropi_sigma=args.ropi_sigma,
        use_tcot=args.use_tcot,
        cost_encoder=cost_encoder,
        ot_cpu=args.ot_cpu,
    )
    log_message(f"imitation reward: ropi; reward type: {rewarder.reward_type}", stage="setup")
    log_message(
        "ROPI hparams: "
        f"lambda1 {rewarder.lamda1}; lambda2 {rewarder.lamda2}; "
        f"sigma {rewarder.ropi_sigma}",
        stage="setup",
    )

    data_specs = [
        obs_spec[args.obs_type],
        action_spec,
        specs.Array((1,), np.float32, "reward"),
        specs.Array((1,), np.float32, "discount"),
    ]
    replay_storage = ReplayBufferStorage(data_specs, work_dir / "buffer")
    replay_loader = make_replay_loader(
        replay_dir=work_dir / "buffer",
        max_size=args.replay_buffer_size,
        batch_size=args.batch_size,
        num_workers=args.replay_buffer_num_workers,
        save_experiences=args.save_experiences,
        nstep=args.nstep,
        discount=args.discount,
    )
    replay_iter_state: Dict[str, object] = {"iter": None}
    video_recorder = VideoRecorder(work_dir if args.save_eval_video else None, fps=args.eval_video_fps)

    max_steps = args.num_train_frames // args.action_repeat
    seed_steps = args.num_seed_frames // args.action_repeat

    global_step = 0
    global_episode = 0
    outer_iter = 0
    start_time = time.time()
    progress_bar = TrainingProgress(max_steps, label=f"MetaWorld {args.task_name}")

    while global_step < max_steps:
        outer_iter += 1

        episodes_in_outer = 0
        outer_episodes: List[Dict] = []
        collected_steps = 0
        imitation_return_batch = 0.0
        trajectory_reward_batch = 0.0
        env_return_batch = 0.0
        success_batch = []
        update_calls = 0
        update_steps = 0
        update_metrics = {}
        used_horizon_batch = []

        outer_epsilon = rewarder.epsilon

        # First collect complete agent trajectories. They are kept outside the
        # replay buffer until ROPI has produced trajectory-consistent rewards.
        while episodes_in_outer < args.agent_traj_batch and global_step < max_steps:
            episode = collect_one_episode(
                env=env,
                agent=agent,
                obs_type=args.obs_type,
                global_step=global_step,
                seed_steps=seed_steps,
                batch_size=args.batch_size,
                replay_storage=replay_storage,
                replay_loader=replay_loader,
                replay_iter_state=replay_iter_state,
                progress_bar=progress_bar,
            )
            global_step = episode["next_global_step"]
            global_episode += 1
            collected_steps += episode["episode_len"]
            episodes_in_outer += 1

            env_return_batch += float(episode["env_reward"])
            success_batch.append(episode["success"])
            outer_episodes.append(episode)

            update_calls += int(episode["update_calls"])
            update_steps += int(episode["update_steps"])
            if episode["update_metrics"]:
                update_metrics = episode["update_metrics"]

        if episodes_in_outer == 0:
            break

        sampled_experts = sample_expert_batch(
            expert_trajectories=expert_trajectories,
            expert_traj_batch=args.expert_traj_batch,
        )
        # Compute one ROPI reward sequence per collected episode, then write the
        # relabeled transitions to replay for the next actor/critic updates.
        reward_out = rewarder.compute_rewards(
            agent_trajectories=[episode["reward_obs"] for episode in outer_episodes],
            expert_trajectories=sampled_experts,
        )
        if len(reward_out.per_step_rewards) != len(outer_episodes):
            raise RuntimeError(
                "ROPI reward batch size mismatch in outer-batch mode: "
                f"got {len(reward_out.per_step_rewards)} rewards for {len(outer_episodes)} episodes"
            )
        for episode, rewards, traj_reward in zip(
            outer_episodes, reward_out.per_step_rewards, reward_out.trajectory_rewards
        ):
            add_episode_to_replay(replay_storage, episode, rewards, args.obs_type)
            imitation_return_batch += float(np.sum(rewards))
            trajectory_reward_batch += float(traj_reward)
        used_horizon_batch.extend([int(reward_out.used_horizon)] * len(outer_episodes))

        if outer_iter % args.log_every_outer == 0:
            elapsed = time.time() - start_time
            fps = global_step / max(elapsed, 1e-6)
            mean_success = float(np.mean(success_batch))
            mean_used_horizon = float(np.mean(used_horizon_batch)) if used_horizon_batch else 0.0
            reward_prefix = "ropi"
            log_message(
                f"outer {outer_iter} | step {global_step}/{max_steps}; episodes {global_episode}; "
                f"batch steps {collected_steps}; replay {len(replay_storage)}; "
                f"update calls {update_calls}; update steps {update_steps}; "
                f"env return {env_return_batch:.2f}; imitation return {imitation_return_batch:.2f}; "
                f"trajectory reward {trajectory_reward_batch:.2f}; "
                f"success {mean_success:.3f}; fps {fps:.1f}; "
                f"{reward_prefix} epsilon {outer_epsilon:.6f}; "
                f"{reward_prefix} cost scale {rewarder.cost_scale:.6f}; "
                f"{reward_prefix} used horizon {mean_used_horizon:.1f}",
                stage="train",
            )
            if update_metrics:
                brief = {k: float(v) for k, v in update_metrics.items() if np.isscalar(v)}
                if brief:
                    log_message(f"update metrics: {brief}", stage="train")
            else:
                brief = {}

            if wandb_run is not None:
                payload = {
                    "outer_iter": outer_iter,
                    "global_step": global_step,
                    "global_frame": global_step * args.action_repeat,
                    "global_episode": global_episode,
                    "batch_steps": collected_steps,
                    "replay_size": len(replay_storage),
                    "update_calls": update_calls,
                    "update_steps": update_steps,
                    "env_return_batch": env_return_batch,
                    "imitation_return_batch": imitation_return_batch,
                    "trajectory_reward_batch": trajectory_reward_batch,
                    "success_batch": mean_success,
                    "reward_branch": args.reward_branch,
                    f"{reward_prefix}_epsilon": float(outer_epsilon),
                    f"{reward_prefix}_cost_scale": float(rewarder.cost_scale),
                    f"{reward_prefix}_used_horizon": mean_used_horizon,
                    f"{reward_prefix}_reward_type": rewarder.reward_type,
                    "fps": fps,
                }
                payload.update(
                    {
                        "ropi_lamda1": float(rewarder.lamda1),
                        "ropi_lamda2": float(rewarder.lamda2),
                        "ropi_sigma": float(rewarder.ropi_sigma),
                        "ropi_max_iter": int(rewarder.max_iter),
                    }
                )
                payload.update(brief)
                wandb_run.log(payload, step=global_step)

        if (
            args.save_snapshot_every_outer > 0
            and outer_iter % args.save_snapshot_every_outer == 0
        ):
            save_snapshot(agent, work_dir, global_step, global_episode)

        if args.eval_every_outer > 0 and outer_iter % args.eval_every_outer == 0:
            eval_metrics = evaluate_policy(
                eval_env=eval_env,
                agent=agent,
                args=args,
                global_step=global_step,
                video_recorder=video_recorder,
            )
            log_message(
                f"step {global_step}; return {eval_metrics['eval_episode_return']:.2f}; "
                f"success {eval_metrics['eval_success']:.3f}; "
                f"length {eval_metrics['eval_episode_length']:.1f}",
                stage="eval",
            )
            if wandb_run is not None:
                wandb_run.log(eval_metrics, step=global_step)

    save_snapshot(agent, work_dir, global_step, global_episode)
    log_message("training complete", stage="done")
    log_message(
        f"final step: {global_step}; final episode: {global_episode}; work dir: {work_dir}",
        stage="done",
    )
    progress_bar.close()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
