import datetime
import io
import random
import traceback
from collections import defaultdict
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset
import pickle


def episode_len(episode):
    # subtract -1 because the dummy first transition
    return next(iter(episode.values())).shape[0] - 1


def save_episode(episode, fn):
    with io.BytesIO() as bs:
        np.savez_compressed(bs, **episode)
        bs.seek(0)
        with fn.open('wb') as f:
            f.write(bs.read())


def load_episode(fn):
    with fn.open('rb') as f:
        episode = np.load(f)
        episode = {k: episode[k] for k in episode.keys()}
        return episode


def _load_hdf5_dict(dataset_path):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            f"h5py is required to read expert dataset: {dataset_path}"
        ) from exc

    data = {}
    with h5py.File(dataset_path, 'r') as f:
        for key in ['observations', 'actions', 'rewards', 'terminals', 'timeouts', 'dones_float', 'next_observations']:
            if key in f:
                data[key] = f[key][:]
    return data


def _compute_done_mask(data, num_steps):
    done = np.zeros((num_steps,), dtype=bool)
    for key in ['dones_float', 'terminals', 'timeouts']:
        if key in data:
            arr = np.asarray(data[key]).reshape(-1)
            if arr.shape[0] != num_steps:
                raise ValueError(f"{key} has shape {arr.shape}, expected ({num_steps},)")
            done |= arr >= 0.5

    if 'observations' in data and 'next_observations' in data and num_steps > 1:
        obs = np.asarray(data['observations'])
        next_obs = np.asarray(data['next_observations'])
        if obs.shape[0] == num_steps and next_obs.shape[0] == num_steps:
            jump = np.linalg.norm(obs[1:] - next_obs[:-1], axis=1) > 1e-6
            done[:-1] |= jump

    done[-1] = True
    return done


def _split_transition_dict(data):
    required = ['observations', 'actions']
    for key in required:
        if key not in data:
            raise ValueError(f"Missing key '{key}' in expert dataset")

    observations = np.asarray(data['observations'], dtype=np.float32)
    actions = np.asarray(data['actions'], dtype=np.float32)
    if observations.shape[0] != actions.shape[0]:
        raise ValueError(
            f"observations/actions length mismatch: {observations.shape[0]} vs {actions.shape[0]}"
        )
    if observations.shape[0] == 0:
        raise ValueError("Expert dataset is empty")

    rewards = np.asarray(
        data.get('rewards', np.zeros((observations.shape[0],), dtype=np.float32)),
        dtype=np.float32,
    ).reshape(-1)
    if rewards.shape[0] != observations.shape[0]:
        raise ValueError(
            f"rewards length mismatch: {rewards.shape[0]} vs {observations.shape[0]}"
        )

    done = _compute_done_mask(data, observations.shape[0])
    end_indices = np.flatnonzero(done)

    episodes_obs = []
    episodes_actions = []
    episodes_rewards = []
    start = 0
    for end in end_indices:
        if end < start:
            continue
        episodes_obs.append(observations[start:end + 1].astype(np.float32))
        episodes_actions.append(actions[start:end + 1].astype(np.float32))
        episodes_rewards.append(rewards[start:end + 1].astype(np.float32))
        start = end + 1

    if len(episodes_obs) == 0:
        raise ValueError("Failed to split expert transitions into episodes")

    return {
        'pixels': None,
        'features': episodes_obs,
        'actions': episodes_actions,
        'rewards': episodes_rewards,
        'pixels_large': None,
    }


def load_expert_episodes(dataset_path):
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Expert dataset not found: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    if suffix == '.npy':
        raw_data = np.load(dataset_path, allow_pickle=True)
    elif suffix in {'.hdf5', '.h5'}:
        raw_data = _load_hdf5_dict(dataset_path)
    else:
        with dataset_path.open('rb') as f:
            raw_data = pickle.load(f)

    if (
        isinstance(raw_data, np.ndarray)
        and raw_data.ndim >= 3
        and raw_data.shape[-1] >= 4
        and raw_data.dtype == object
    ):
        features = [np.stack(traj[:, 0]).astype(np.float32) for traj in raw_data]
        actions = [np.stack(traj[:, 1]).astype(np.float32) for traj in raw_data]
        rewards = [np.asarray(traj[:, 2], dtype=np.float32) for traj in raw_data]
        return {
            'pixels': None,
            'features': features,
            'actions': actions,
            'rewards': rewards,
            'pixels_large': None,
        }

    if isinstance(raw_data, (list, tuple)):
        if len(raw_data) != 5:
            raise ValueError(
                f"Unsupported expert list/tuple format in {dataset_path}; expected 5 elements, got {len(raw_data)}"
            )
        pixels, features, actions, rewards, pixels_large = raw_data
        return {
            'pixels': list(pixels),
            'features': list(features),
            'actions': list(actions),
            'rewards': list(rewards),
            'pixels_large': list(pixels_large),
        }

    if isinstance(raw_data, dict):
        return _split_transition_dict(raw_data)

    raise ValueError(f"Unsupported expert dataset format in {dataset_path}: {type(raw_data)}")


class ReplayBufferStorage:
    def __init__(self, data_specs, replay_dir):
        self._data_specs = data_specs
        self._replay_dir = replay_dir
        replay_dir.mkdir(exist_ok=True)
        (replay_dir / 'backup').mkdir(exist_ok=True)
        self._current_episode = defaultdict(list)
        self._preload()

    def __len__(self):
        return self._num_transitions

    def add(self, time_step):
        for spec in self._data_specs:
            value = time_step[spec.name]
            if np.isscalar(value):
                value = np.full(spec.shape, value, spec.dtype)
            assert spec.shape == value.shape and spec.dtype == value.dtype
            self._current_episode[spec.name].append(value)
        if time_step.last():
            episode = dict()
            for spec in self._data_specs:
                value = self._current_episode[spec.name]
                episode[spec.name] = np.array(value, spec.dtype)
            self._current_episode = defaultdict(list)

            self._store_episode(episode)

    def _preload(self):
        self._num_episodes = 0
        self._num_transitions = 0
        for fn in self._replay_dir.glob('*.npz'):
            _, _, eps_len = fn.stem.split('_')
            self._num_episodes += 1
            self._num_transitions += int(eps_len)

    def _store_episode(self, episode):
        eps_idx = self._num_episodes
        eps_len = episode_len(episode)
        self._num_episodes += 1
        self._num_transitions += eps_len
        ts = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
        eps_fn = f'{ts}_{eps_idx}_{eps_len}.npz'
        save_episode(episode, self._replay_dir / eps_fn)

    def update_parameters(self, parameters):
        for k, v in parameters.items():
            self.__dict__[k] = v
        
        data = {'_discount': self._discount}
        fn = self._replay_dir / 'parameters.pkl'
        with open(str(fn), 'wb') as f:
            pickle.dump(data, f)


class ReplayBuffer(IterableDataset):
    def __init__(self, replay_dir, max_size, num_workers, nstep, discount,
                 fetch_every, save_experiences, return_extra_fields=False):
        self._replay_dir = replay_dir
        self._size = 0
        self._max_size = max_size
        self._num_workers = max(1, num_workers)
        self._episode_fns = []
        self._episodes = dict()
        self._nstep = nstep
        self._discount = discount
        self._fetch_every = fetch_every
        self._samples_since_last_fetch = fetch_every
        self._save_experiences = save_experiences
        self._return_extra_fields = return_extra_fields

    def _sample_episode(self):
        eps_fn = random.choice(self._episode_fns)
        
        return self._episodes[eps_fn]

    def _store_episode(self, eps_fn):
        try:
            episode = load_episode(eps_fn)
        except:
            return False
        eps_len = episode_len(episode)
        while eps_len + self._size > self._max_size:
            early_eps_fn = self._episode_fns.pop(0)
            early_eps = self._episodes.pop(early_eps_fn)
            self._size -= episode_len(early_eps)
            early_eps_fn.unlink(missing_ok=True)
        self._episode_fns.append(eps_fn)
        self._episode_fns.sort()
        self._episodes[eps_fn] = episode
        self._size += eps_len

        if self._save_experiences:
            eps_fn.replace(eps_fn.parent / 'backup' / eps_fn.name)
        else:
            eps_fn.unlink(missing_ok=True)
        return True

    def _try_fetch(self):
        if self._samples_since_last_fetch < self._fetch_every:
            return

        fn = self._replay_dir / 'parameters.pkl'
        if os.path.exists(fn):
            with fn.open('rb') as f:
                parameters = pickle.load(f)
                for k, v in parameters.items():
                    self.__dict__[k] = v
            
        self._samples_since_last_fetch = 0
        try:
            worker_id = torch.utils.data.get_worker_info().id
        except:
            worker_id = 0
        eps_fns = sorted(self._replay_dir.glob('*.npz'), reverse=True)
        fetched_size = 0
        for eps_fn in eps_fns:
            eps_idx, eps_len = [int(x) for x in eps_fn.stem.split('_')[1:]]
            if eps_idx % self._num_workers != worker_id:
                continue
            if eps_fn in self._episodes.keys():
                break
            if fetched_size + eps_len > self._max_size:
                break
            fetched_size += eps_len
            if not self._store_episode(eps_fn):
                break

    def _sample(self):
        try:
            self._try_fetch()
        except:
            traceback.print_exc()

        # DataLoader workers can start before the first episode file appears on disk.
        # Wait briefly and keep fetching until at least one episode is available.
        deadline = time.time() + 30.0
        while len(self._episode_fns) == 0:
            if time.time() >= deadline:
                raise RuntimeError(
                    f"ReplayBuffer has no available episodes in {self._replay_dir} after waiting 30s"
                )
            time.sleep(0.01)
            self._samples_since_last_fetch = self._fetch_every
            try:
                self._try_fetch()
            except:
                traceback.print_exc()

        self._samples_since_last_fetch += 1
        episode = self._sample_episode()
        # add +1 for the first dummy transition
        idx = np.random.randint(0, episode_len(episode) - self._nstep + 1) + 1

        obs = episode['observation'][idx - 1]
        action = episode['action'][idx]
        reward = np.zeros_like(episode['reward'][idx])
        discount = np.ones_like(episode['discount'][idx])
        for i in range(self._nstep):
            step_reward = episode['reward'][idx + i]
            reward += discount * step_reward
            discount *= episode['discount'][idx + i] * self._discount
        next_obs = episode['observation'][idx + self._nstep - 1]

        if self._return_extra_fields:
            horizon = episode_len(episode)
            t_to_horizon = np.full_like(reward, horizon - idx + 1, dtype=np.float32)
            match = np.zeros_like(reward, dtype=np.float32)
            return (obs, action, reward, discount, next_obs, t_to_horizon, match)

        return (obs, action, reward, discount, next_obs)

    def __iter__(self):
        while True:
            yield self._sample()


class ExpertReplayBuffer(IterableDataset):
    def __init__(self, dataset_path, num_demos, obs_type):
        data = load_expert_episodes(dataset_path)
        if obs_type == 'pixels':
            obses = data['pixels']
            if obses is None:
                raise ValueError(
                    f"obs_type=pixels requires pixel demos, but dataset only provides feature trajectories: {dataset_path}"
                )
        elif obs_type == 'features':
            obses = data['features']
        else:
            raise ValueError(f"Unsupported obs_type: {obs_type}")
        actions = data['actions']

        self._episodes = []
        max_demos = min(num_demos, len(obses), len(actions))
        if max_demos <= 0:
            raise ValueError(f"No expert trajectories available in {dataset_path}")
        for i in range(max_demos):
            episode = dict(observation=obses[i], action=actions[i])
            self._episodes.append(episode)

    def _sample_episode(self):
        episode = random.choice(self._episodes)
        return episode

    def _sample(self):
        episode = self._sample_episode()
        idx = np.random.randint(0, episode_len(episode)) + 1
        obs = episode['observation'][idx]
        action = episode['action'][idx]

        return (obs, action)

    def __iter__(self):
        while True:
            yield self._sample()


def _worker_init_fn(worker_id):
    seed = np.random.get_state()[1][0] + worker_id
    np.random.seed(seed)
    random.seed(seed)


def make_replay_loader(replay_dir, max_size, batch_size, num_workers,
                       save_experiences, nstep, discount, return_extra_fields=False):
    max_size_per_worker = max_size // max(1, num_workers)

    iterable = ReplayBuffer(replay_dir,
                            max_size_per_worker,
                            num_workers,
                            nstep,
                            discount,
                            fetch_every=1000,
                            save_experiences=save_experiences,
                            return_extra_fields=return_extra_fields)

    loader = torch.utils.data.DataLoader(iterable,
                                         batch_size=batch_size,
                                         num_workers=num_workers,
                                         pin_memory=True,
                                         worker_init_fn=_worker_init_fn)
    return loader


def make_expert_replay_loader(replay_dir, batch_size, num_demos, obs_type,
                              num_workers=0):
    iterable = ExpertReplayBuffer(replay_dir, num_demos, obs_type)

    loader = torch.utils.data.DataLoader(iterable,
                                         batch_size=batch_size,
                                         num_workers=num_workers,
                                         pin_memory=True,
                                         worker_init_fn=_worker_init_fn)
    return loader
