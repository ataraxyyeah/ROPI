#!/usr/bin/env python3
"""Train or load an SB3 expert and collect fixed-length ROPI demonstrations."""

import argparse
import pickle
from pathlib import Path

import numpy as np


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="Hopper-v2", help="Gym MuJoCo environment ID")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Existing Stable-Baselines3 model .zip")
    source.add_argument("--train-steps", type=positive_int, help="Train PPO using this many environment steps")
    parser.add_argument("--algorithm", choices=("PPO", "SAC", "TD3"), default="PPO", help="Algorithm of an existing model (training uses PPO)")
    parser.add_argument("--save-model", type=Path, help="Save the PPO model after training")
    parser.add_argument("--num-demos", type=positive_int, default=1)
    parser.add_argument("--horizon", type=positive_int, default=1000, help="Required number of steps in every trajectory")
    parser.add_argument("--max-attempts", type=positive_int, default=100, help="Maximum evaluation episodes to try")
    parser.add_argument("--min-return", type=float, default=None, help="Optional minimum undiscounted episode return")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="Output pickle; defaults to data/mujoco_expert_trajectories/<env>/expert_demos.pkl")
    return parser.parse_args()


def collect_demos(env, model, num_demos, horizon, max_attempts, min_return, seed):
    """Keep only full-length episodes, with optional return filtering."""
    demos = []
    for attempt in range(max_attempts):
        env.seed(seed + attempt)
        observation = env.reset()
        rows = []
        total_return = 0.0
        for _ in range(horizon):
            action, _ = model.predict(observation, deterministic=True)
            action = np.asarray(action).copy()
            next_observation, reward, done, _ = env.step(action)
            rows.append((np.asarray(observation).copy(), action, float(reward), np.asarray(next_observation).copy()))
            total_return += float(reward)
            observation = next_observation
            if done:
                break
        accepted = len(rows) == horizon and (min_return is None or total_return >= min_return)
        print("attempt %d: steps=%d, return=%.2f, %s" % (attempt + 1, len(rows), total_return, "accepted" if accepted else "rejected"), flush=True)
        if accepted:
            # Explicit object array preserves the four fields and permits demo[:, 0].
            trajectory = np.empty((horizon, 4), dtype=object)
            for i, row in enumerate(rows):
                trajectory[i] = row
            demos.append(trajectory)
            if len(demos) == num_demos:
                return demos
    raise RuntimeError("Collected %d/%d qualifying demonstrations in %d attempts; no output was written. Improve the expert, adjust --min-return or --horizon, or increase --max-attempts." % (len(demos), num_demos, max_attempts))


def main():
    args = parse_args()
    if args.save_model and args.model:
        raise SystemExit("--save-model is for newly trained models; omit it when using --model")
    try:
        import gym
        from stable_baselines3 import PPO, SAC, TD3
    except ImportError as exc:
        raise SystemExit("Install the MuJoCo environment and stable-baselines3==1.8.0; see README. Missing: %s" % exc) from exc

    if args.model and not args.model.is_file():
        raise SystemExit("Model not found: %s" % args.model)
    env = gym.make(args.env)
    try:
        env.seed(args.seed)
        if args.train_steps:
            print("Training a PPO expert for %d environment steps..." % args.train_steps, flush=True)
            model = PPO("MlpPolicy", env, seed=args.seed, verbose=1)
            model.learn(total_timesteps=args.train_steps)
            if args.save_model:
                args.save_model.parent.mkdir(parents=True, exist_ok=True)
                model.save(str(args.save_model))
                print("Saved model: %s" % args.save_model, flush=True)
        else:
            model = {"PPO": PPO, "SAC": SAC, "TD3": TD3}[args.algorithm].load(str(args.model), env=env)
        env_limit = getattr(env, "_max_episode_steps", None)
        if env_limit is not None and args.horizon > env_limit:
            raise SystemExit("--horizon exceeds this environment's episode limit (%d)" % env_limit)
        demos = collect_demos(env, model, args.num_demos, args.horizon, args.max_attempts, args.min_return, args.seed + 10000)
    finally:
        env.close()
    root = Path(__file__).resolve().parents[2]
    output = args.output or root / "data" / "mujoco_expert_trajectories" / args.env / "expert_demos.pkl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        pickle.dump(demos, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print("Saved %d demonstrations to %s" % (len(demos), output), flush=True)


if __name__ == "__main__":
    main()
