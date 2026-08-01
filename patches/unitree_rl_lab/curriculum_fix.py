"""Robust replacement for ``mdp.lin_vel_cmd_levels``.

The shipped version can silently freeze the velocity command range at its initial
``(-0.1, 0.1)`` for an entire run. Two problems, both in this line and the one after it::

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:

1. **The gate needs a reset on one exact step.** ``CurriculumManager.compute`` only runs
   from ``_reset_idx``, so the modulo is tested only on steps where at least one env
   terminates. Which envs those are is fixed by the initial episode-length phases, so the
   *same* handful of envs (~2 out of 2048) is sampled every single time.
2. **The decision is then made from those ~2 envs.** ``env_ids`` is the resetting subset,
   so ``reward`` is a 2-sample mean. On rough terrain two unlucky envs can sit below the
   threshold indefinitely.

Observed on the Go2 stairs teacher: 27 consecutive gate opportunities, no promotion, so
``Curriculum/lin_vel_cmd_levels`` read exactly ``0.1000`` for 1148 iterations while
``Episode_Reward/track_lin_vel_xy`` sat at 1.45 — well over the 1.2 bar. The run trained
against ±0.1 m/s commands, which also starves the terrain curriculum: promotion needs 4 m
of displacement per 20 s episode, and 0.1 m/s can only cover 2 m, so
``Curriculum/terrain_levels`` stayed pinned at 0.0000 too.

The fix keeps the promotion rule (+0.1 per episode-length of steps, once the tracking
reward clears 80% of its weight) and changes only how the two inputs are measured:
edge-trigger on the episode counter instead of an exact modulo hit, and average the reward
rate over every env that is at least a quarter through its episode.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges
    reward_term = env.reward_manager.get_term_cfg(reward_term_name)

    # edge-triggered: fires once per max_episode_length of steps, on whatever reset
    # happens to come first, rather than requiring one to land on the exact step
    epoch = int(env.common_step_counter // env.max_episode_length)
    if epoch > getattr(env, "_lin_vel_cmd_epoch", -1):
        env._lin_vel_cmd_epoch = epoch

        # reward *rate* over all envs, so the decision is not a 2-sample mean.
        # normalising by elapsed time (not max_episode_length_s) keeps mid-episode envs
        # on the same scale as the original full-episode quantity.
        sums = env.reward_manager._episode_sums[reward_term_name]
        elapsed = (env.episode_length_buf.float() * env.step_dt).clamp(min=env.step_dt)
        rate = sums / elapsed
        # envs that just reset carry almost no signal
        mature = env.episode_length_buf > 0.25 * env.max_episode_length
        reward = rate[mature].mean() if bool(mature.any()) else rate.mean()

        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)
