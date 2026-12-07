"""Standalone MetaWorld implementation of the ROPI trajectory reward.

The functions below expose the cost, log-kernel, transport plan, and reward
projection as separate steps so readers can inspect the ROPI pipeline without
cross-referencing older reward modules.
"""

import dataclasses
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch


_EPS = 1e-12


@dataclasses.dataclass
class ROPIPairOutput:
    """Outputs for one expert-policy trajectory pair."""

    rewards: torch.Tensor
    transport_plan: torch.Tensor
    cost_matrix: torch.Tensor
    time_diff: torch.Tensor


@dataclasses.dataclass
class ROPIRewardOutput:
    """Batch output consumed by the MetaWorld training loop."""

    per_step_rewards: List[np.ndarray]
    trajectory_rewards: np.ndarray
    coupling: np.ndarray
    trajectory_cost: np.ndarray
    step_cost: np.ndarray
    alpha_t: np.ndarray
    used_horizon: int
    epsilon: float
    cost_scale: float
    reward_type: str
    trajectory_dual_potential: Optional[np.ndarray] = None
    step_dual_potential: Optional[np.ndarray] = None


def _flatten_traj(traj: torch.Tensor) -> torch.Tensor:
    """Flatten all non-time axes so image features and states share one path."""
    if traj.ndim < 2:
        raise ValueError(f"Trajectory must have shape [T, ...], got {tuple(traj.shape)}")
    return traj.reshape(traj.shape[0], -1).float()


def compute_sequence_cost(
    expert_traj: torch.Tensor,
    policy_traj: torch.Tensor,
    tcot: bool = False,
    cost_mode: str = "cosine",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """ROPI sequence cost used by the MetaWorld rewarder.

    The default uses cosine distance between flattened trajectory features.
    """
    expert = _flatten_traj(expert_traj)
    policy = _flatten_traj(policy_traj)
    if expert.shape[1] != policy.shape[1]:
        raise ValueError(
            "ROPI feature dimension mismatch: "
            f"expert={tuple(expert.shape)}, policy={tuple(policy.shape)}"
        )

    pairwise_dist = torch.cdist(expert, policy).clamp_min(0.0)
    if cost_mode == "sqrt_euclidean":
        cost = torch.sqrt(pairwise_dist)
    elif cost_mode == "euclidean":
        cost = pairwise_dist
    elif cost_mode == "sqeuclidean":
        cost = pairwise_dist.pow(2)
    elif cost_mode == "cosine":
        expert_norm = expert / expert.norm(dim=1, keepdim=True).clamp_min(_EPS)
        policy_norm = policy / policy.norm(dim=1, keepdim=True).clamp_min(_EPS)
        cost = (1.0 - torch.mm(expert_norm, policy_norm.t())).clamp_min(0.0)
    else:
        raise ValueError(f"Unsupported cost_mode: {cost_mode}")

    n, m = cost.shape
    time_diff = torch.zeros((n, m), device=cost.device, dtype=cost.dtype)
    if tcot:
        row_pos = torch.arange(n, dtype=cost.dtype, device=cost.device) / float(n)
        col_pos = torch.arange(m, dtype=cost.dtype, device=cost.device) / float(m)
        time_diff = torch.abs(row_pos[:, None] - col_pos[None, :])
        cost = cost * (1.0 + time_diff)
    return cost, time_diff


def ropi_log_kernel(
    cost: torch.Tensor,
    lamda1: float,
    lamda2: float,
    sigma: float,
) -> torch.Tensor:
    """Build the log-domain kernel used by Sinkhorn.

    ROPI adds an order-preserving bonus and a temporal prior to the raw
    feature cost before entropy-regularized transport is solved.
    """
    if lamda1 <= 0.0:
        raise ValueError("ROPI lambda_1 must be positive.")
    if lamda2 <= 0.0:
        raise ValueError("ROPI lambda_2 must be positive.")
    if sigma <= 0.0:
        raise ValueError("ROPI sigma must be positive.")

    inv_diff_moment, log_prior = ropi_regularization_terms(cost, lamda1, sigma)
    return log_prior + (inv_diff_moment - cost) / lamda2


def ropi_regularization_terms(
    cost: torch.Tensor,
    lamda1: float,
    sigma: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the ROPI order bonus and log temporal prior used by the kernel."""
    if lamda1 <= 0.0:
        raise ValueError("ROPI lambda_1 must be positive.")
    if sigma <= 0.0:
        raise ValueError("ROPI sigma must be positive.")

    n, m = cost.shape
    diagonal_norm = math.sqrt(1.0 / float(n * n) + 1.0 / float(m * m))
    log_prior_norm = -math.log(sigma * math.sqrt(2.0 * math.pi))

    dtype = cost.dtype
    row_pos = torch.arange(1, n + 1, dtype=dtype, device=cost.device) / float(n)
    col_pos = torch.arange(1, m + 1, dtype=dtype, device=cost.device) / float(m)
    order_diff = row_pos[:, None] - col_pos[None, :]
    inv_diff_moment = lamda1 / (order_diff.pow(2) + 1.0)
    ell = order_diff.abs() / diagonal_norm
    log_prior = log_prior_norm - ell.pow(2) / (2.0 * sigma * sigma)
    return inv_diff_moment, log_prior


def sinkhorn_from_log_kernel(
    log_kernel: torch.Tensor,
    a_ot: torch.Tensor,
    b_ot: torch.Tensor,
    max_iter: int,
) -> torch.Tensor:
    """Solve balanced optimal transport in log space for numerical stability."""
    if max_iter <= 0:
        raise ValueError("ROPI max_iter must be positive.")

    a = a_ot.to(device=log_kernel.device, dtype=log_kernel.dtype)
    b = b_ot.to(device=log_kernel.device, dtype=log_kernel.dtype)
    log_a = torch.log(a.clamp_min(_EPS))
    log_b = torch.log(b.clamp_min(_EPS))
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    for _ in range(int(max_iter)):
        log_u = log_a - torch.logsumexp(log_kernel + log_v.view(1, -1), dim=1)
        log_v = log_b - torch.logsumexp(log_kernel + log_u.view(-1, 1), dim=0)
    log_transport = log_u.view(-1, 1) + log_kernel + log_v.view(1, -1)
    return torch.exp(log_transport)


def compute_ropi_pair(
    expert_traj: torch.Tensor,
    policy_traj: torch.Tensor,
    lamda1: float,
    lamda2: float,
    max_iter: int,
    sigma: float = 1.0,
    tcot: bool = False,
    reward_form: str = "cost",
    cost_mode: str = "cosine",
) -> ROPIPairOutput:
    """Compare one expert trajectory with one policy trajectory.

    The returned reward vector is indexed by policy time step, so it can be
    written back into the replay buffer as per-step imitation reward.
    """
    cost, time_diff = compute_sequence_cost(
        expert_traj,
        policy_traj,
        tcot=tcot,
        cost_mode=cost_mode,
    )
    a_ot = torch.full(
        (cost.shape[0],),
        1.0 / float(cost.shape[0]),
        device=cost.device,
        dtype=cost.dtype,
    )
    b_ot = torch.full(
        (cost.shape[1],),
        1.0 / float(cost.shape[1]),
        device=cost.device,
        dtype=cost.dtype,
    )
    log_kernel = ropi_log_kernel(cost, lamda1, lamda2, sigma)
    transport_plan = sinkhorn_from_log_kernel(log_kernel, a_ot, b_ot, max_iter)
    reward_form = str(reward_form).strip().lower()
    if reward_form == "cost":
        rewards = -(cost * transport_plan).sum(dim=0)
    elif reward_form == "objective":
        inv_diff_moment, log_prior = ropi_regularization_terms(cost, lamda1, sigma)
        log_transport = torch.log(transport_plan.clamp_min(_EPS))
        regularized_cost = cost - inv_diff_moment + lamda2 * (log_transport - log_prior)
        rewards = -(regularized_cost * transport_plan).sum(dim=0)
    else:
        raise ValueError(f"Unsupported ROPI reward_form: {reward_form}")
    return ROPIPairOutput(
        rewards=rewards,
        transport_plan=transport_plan,
        cost_matrix=cost,
        time_diff=time_diff,
    )


class ROPIRewarder:
    """MetaWorld trajectory rewarder using the ROPI per-step reward form."""

    def __init__(
        self,
        device: torch.device,
        obs_type: str,
        lamda1: float = 50.0,
        lamda2: float = 0.1,
        max_iter: int = 50,
        ropi_sigma: float = 1.0,
        use_tcot: bool = False,
        cost_encoder=None,
        ot_cpu: bool = False,
        ropi_reward_form: str = "cost",
        ropi_cost_mode: str = "cosine",
    ):
        if lamda1 <= 0.0:
            raise ValueError("ROPI lambda_1 must be positive.")
        if lamda2 <= 0.0:
            raise ValueError("ROPI lambda_2 must be positive.")
        if ropi_sigma <= 0.0:
            raise ValueError("ROPI sigma must be positive.")
        if max_iter <= 0:
            raise ValueError("ROPI max_iter must be positive.")

        self.device = device
        self.obs_type = obs_type
        self.lamda1 = float(lamda1)
        self.lamda2 = float(lamda2)
        self.max_iter = int(max_iter)
        self.ropi_sigma = float(ropi_sigma)
        self.use_tcot = bool(use_tcot)
        self.cost_encoder = cost_encoder
        self.ot_cpu = bool(ot_cpu)
        self.ropi_reward_form = str(ropi_reward_form).strip().lower()
        if self.ropi_reward_form not in {"cost", "objective"}:
            raise ValueError(f"Unsupported ropi_reward_form: {ropi_reward_form}")
        self.ropi_cost_mode = str(ropi_cost_mode).strip().lower()
        if self.ropi_cost_mode not in {"sqrt_euclidean", "euclidean", "sqeuclidean", "cosine"}:
            raise ValueError(f"Unsupported ropi_cost_mode: {ropi_cost_mode}")

        # Compatibility attributes used by the training logging code.
        self.reward_type = "ropi" if self.ropi_reward_form == "cost" else "ropi_objective"
        self.cost_scale = 1.0
        self.epsilon = self.lamda2
        self.sinkhorn_iters = self.max_iter
        self.solver = "ropi"

    def encode_trajectory(self, obs_traj: np.ndarray) -> torch.Tensor:
        """Convert raw observations to the feature space used by the cost."""
        obs = torch.as_tensor(obs_traj, device=self.device).float()
        if self.obs_type == "pixels":
            if self.cost_encoder is None:
                raise ValueError("pixels mode requires a cost_encoder")
            with torch.no_grad():
                obs = self.cost_encoder(obs, spacial=False)
        elif self.obs_type != "features":
            raise NotImplementedError(f"Unsupported obs_type: {self.obs_type}")
        return obs.cpu() if self.ot_cpu else obs

    @staticmethod
    def _uniform_alpha(length: int) -> np.ndarray:
        if length <= 0:
            return np.zeros((0,), dtype=np.float32)
        return np.full((length,), 1.0 / float(length), dtype=np.float32)

    def compute_rewards(self, agent_trajectories: Sequence[np.ndarray], expert_trajectories: Sequence[np.ndarray]):
        """Compute ROPI rewards for a batch of complete agent trajectories.

        Each agent trajectory is compared with every selected expert trajectory.
        The expert that yields the highest total reward is used for replay
        relabeling, while the pairwise costs are kept for logging/diagnostics.
        """
        if len(agent_trajectories) == 0:
            raise ValueError("agent_trajectories is empty")
        if len(expert_trajectories) == 0:
            raise ValueError("expert_trajectories is empty")

        with torch.no_grad():
            encoded_agents = [self.encode_trajectory(traj) for traj in agent_trajectories]
            encoded_experts = [self.encode_trajectory(traj) for traj in expert_trajectories]

            num_agents = len(encoded_agents)
            num_experts = len(encoded_experts)
            agent_lengths = [int(emb.shape[0]) for emb in encoded_agents]
            expert_lengths = [int(emb.shape[0]) for emb in encoded_experts]
            if min(agent_lengths) <= 0 or min(expert_lengths) <= 0:
                raise ValueError("All trajectories must have at least one step")

            max_agent_len = max(agent_lengths)
            pair_step_cost = np.zeros(
                (num_agents, num_experts, max_agent_len),
                dtype=np.float32,
            )
            trajectory_cost = np.zeros((num_agents, num_experts), dtype=np.float32)
            selected_coupling = np.zeros((num_agents, num_experts), dtype=np.float32)
            per_episode_rewards: List[np.ndarray] = []
            trajectory_rewards = np.zeros((num_agents,), dtype=np.float32)

            for i, agent_emb in enumerate(encoded_agents):
                # Select the best matching expert per agent episode. This keeps
                # the public interface simple when multiple demos are available.
                best_reward_sum = None
                best_reward = None
                best_expert = 0
                for j, expert_emb in enumerate(encoded_experts):
                    out = compute_ropi_pair(
                        expert_traj=expert_emb,
                        policy_traj=agent_emb,
                        lamda1=self.lamda1,
                        lamda2=self.lamda2,
                        max_iter=self.max_iter,
                        sigma=self.ropi_sigma,
                        tcot=self.use_tcot,
                        reward_form=self.ropi_reward_form,
                        cost_mode=self.ropi_cost_mode,
                    )
                    rewards_np = out.rewards.detach().cpu().numpy().astype(np.float32)
                    step_cost_np = (-rewards_np).astype(np.float32)
                    pair_step_cost[i, j, : rewards_np.shape[0]] = step_cost_np
                    trajectory_cost[i, j] = float(np.sum(step_cost_np))

                    reward_sum = float(np.sum(rewards_np))
                    if best_reward_sum is None or reward_sum > best_reward_sum:
                        best_reward_sum = reward_sum
                        best_reward = rewards_np
                        best_expert = j

                selected_coupling[i, best_expert] = 1.0
                if best_reward is None:
                    best_reward = np.zeros((agent_lengths[i],), dtype=np.float32)
                    best_reward_sum = 0.0
                per_episode_rewards.append(best_reward.astype(np.float32))
                trajectory_rewards[i] = float(best_reward_sum)

        used_horizon = int(min(min(agent_lengths), min(expert_lengths)))
        return ROPIRewardOutput(
            per_step_rewards=per_episode_rewards,
            trajectory_rewards=trajectory_rewards,
            coupling=selected_coupling,
            trajectory_cost=trajectory_cost,
            step_cost=pair_step_cost,
            alpha_t=self._uniform_alpha(max_agent_len),
            used_horizon=used_horizon,
            epsilon=float(self.lamda2),
            cost_scale=1.0,
            reward_type=self.reward_type,
            trajectory_dual_potential=None,
            step_dual_potential=None,
        )
