# Copyright (c) 2025, unitee-sim contributors.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat-ground tests that need per-step intervention: stopping distance and payload.

Usage:
  # 1.4 Stopping distance
  python scripts/rsl_rl/test_flat_advanced.py --task Unitree-Go2-Velocity --headless \\
    --checkpoint <ckpt> --test stop_distance --vx 0.8 --num_envs 64 \\
    --kit_args "..."

  # 1.7 Payload walking
  python scripts/rsl_rl/test_flat_advanced.py --task Unitree-Go2-Velocity --headless \\
    --checkpoint <ckpt> --test payload --vx 0.8 --mass_add 8.0 --num_envs 64 \\
    --kit_args "..."
"""

import argparse
import os
import json
import time
import torch

from isaaclab.app import AppLauncher
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Flat-ground advanced tests: stop distance, payload.")
parser.add_argument("--test", type=str, default="stop_distance",
                    choices=["stop_distance", "payload"])
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--vx", type=float, default=0.8)
parser.add_argument("--mass_add", type=float, default=8.0,
                    help="extra mass in kg (payload test)")
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--tag", type=str, default="flat_adv")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--track_env", type=int, default=0)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from importlib import metadata as _md
import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def run_stop_distance(env, policy, env_cfg):
    """Test 1.4: command stop from steady speed and measure stopping distance."""
    n = env.unwrapped.num_envs
    dt = env.unwrapped.step_dt
    dev = env.unwrapped.device

    # Phase 1: walk at constant speed for 200 steps to reach steady state
    # Phase 2: command zero velocity, measure distance to stop
    cruise_steps = 200
    stop_steps = args_cli.steps - cruise_steps

    cmd_term = env.unwrapped.command_manager._terms.get("base_velocity")
    if cmd_term is None:
        cmd_term = list(env.unwrapped.command_manager._terms.values())[0]

    obs = env.get_observations()
    # set initial command
    cmd_term.command[:, 0] = args_cli.vx
    cmd_term.command[:, 1] = 0.0
    cmd_term.command[:, 2] = 0.0

    start_xy = torch.zeros(n, 2, device=dev)
    stop_xy = torch.zeros(n, 2, device=dev)
    final_xy = torch.zeros(n, 2, device=dev)
    stopped = torch.zeros(n, dtype=torch.bool, device=dev)
    step_stopped = -torch.ones(n, device=dev)  # step index when speed < threshold
    stop_dist = torch.zeros(n, device=dev)

    with torch.inference_mode():
        for t in range(args_cli.steps):
            # At cruise_steps, command zero
            if t == cruise_steps:
                cmd_term.command[:, 0] = 0.0
                cmd_term.command[:, 1] = 0.0
                cmd_term.command[:, 2] = 0.0
                stop_xy = env.unwrapped.scene["robot"].data.root_pos_w[:, :2].clone()
                # Re-seed the random state so resampling (disabled) doesn't move the command
                start_xy = env.unwrapped.scene["robot"].data.root_pos_w[:, :2].clone()

            if t == 0:
                start_xy = env.unwrapped.scene["robot"].data.root_pos_w[:, :2].clone()

            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            if isinstance(obs, tuple):
                obs = obs[0]

            # After stop command, check which envs have stopped (vx < 0.02 m/s)
            if t >= cruise_steps:
                vx_now = env.unwrapped.scene["robot"].data.root_lin_vel_b[:, 0].abs()
                just_stopped = (~stopped) & (vx_now < 0.02)
                step_stopped = torch.where(just_stopped, float(t), step_stopped)
                stopped = stopped | just_stopped

    final_xy = env.unwrapped.scene["robot"].data.root_pos_w[:, :2]
    # For envs that never stopped, use final position
    never_stopped = step_stopped < 0
    step_stopped = torch.where(never_stopped, float(args_cli.steps - 1), step_stopped)
    stop_dist = torch.norm(final_xy - stop_xy, dim=1)

    # Report
    valid = ~never_stopped
    n_valid = int(valid.sum())
    if n_valid > 0:
        s = stop_dist[valid]
        ss = (step_stopped[valid] - cruise_steps) * dt
        print(f"\n=== 1.4 最大停止距离 (指令 {args_cli.vx} → 0 m/s) ===")
        print(f"  成功停止: {n_valid}/{n} envs")
        print(f"  停止距离 中位: {s.median():.3f} m")
        print(f"  停止距离 最大: {s.max():.3f} m")
        print(f"  停止距离 p90: {s.quantile(0.9):.3f} m")
        print(f"  停止时间 中位: {ss.median():.2f} s")
        print(f"  停止时间 最大: {ss.max():.2f} s")
        result = {
            "test": "stop_distance",
            "cmd_vx": args_cli.vx,
            "num_envs": n,
            "n_stopped": n_valid,
            "stop_dist_median": round(float(s.median()), 3),
            "stop_dist_max": round(float(s.max()), 3),
            "stop_dist_p90": round(float(s.quantile(0.9)), 3),
            "stop_time_median": round(float(ss.median()), 2),
            "stop_time_max": round(float(ss.max()), 2),
            "per_env_stop_dist": [round(float(x), 3) for x in stop_dist.tolist()],
        }
    else:
        print(f"=== 1.4 最大停止距离 ===  FAILED: 0/{n} envs stopped")
        result = {"test": "stop_distance", "error": "no env stopped"}

    return result


def run_payload(env, policy, env_cfg):
    """Test 1.7: add payload mass and measure tracking."""
    n = env.unwrapped.num_envs

    cmd_term = env.unwrapped.command_manager._terms.get("base_velocity")
    if cmd_term is None:
        cmd_term = list(env.unwrapped.command_manager._terms.values())[0]

    obs = env.get_observations()
    cmd_term.command[:, 0] = args_cli.vx
    cmd_term.command[:, 1] = 0.0
    cmd_term.command[:, 2] = 0.0

    # Inject payload mass via PhysX API
    robot = env.unwrapped.scene["robot"]
    try:
        # Get current masses: shape (num_envs, num_bodies)
        physx = robot.root_physx_view
        current_mass = physx.get_masses().clone()
        total_before = current_mass.sum(dim=1).mean()
        print(f"[payload] default total mass: {total_before:.2f} kg/env")
        # Add payload to the base body (index 0)
        new_mass = current_mass.clone()
        new_mass[:, 0] = new_mass[:, 0] + args_cli.mass_add
        # set_masses takes (masses, env_ids)
        env_ids = torch.arange(env.unwrapped.num_envs, device="cpu")
        physx.set_masses(new_mass, env_ids)
        # Verify
        masses_after = physx.get_masses()
        total_after = masses_after.sum(dim=1).mean()
        print(f"[payload] total mass after add: {total_after:.2f} kg/env (delta={total_after - total_before:.1f})")
        mass_applied = True
    except Exception as exc:
        print(f"[payload] WARNING: could not set masses ({exc}); proceeding without payload")
        import traceback; traceback.print_exc()
        mass_applied = False

    vx_sum = torch.zeros(n, device=env.unwrapped.device)
    h_sum = torch.zeros(n, device=env.unwrapped.device)
    alive = torch.ones(n, dtype=torch.bool, device=env.unwrapped.device)
    steps_alive = torch.zeros(n, device=env.unwrapped.device)

    with torch.inference_mode():
        for t in range(args_cli.steps):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if isinstance(obs, tuple):
                obs = obs[0]
            live = alive & ~dones.bool().flatten()
            a = live.float()
            vx_sum += env.unwrapped.scene["robot"].data.root_lin_vel_b[:, 0] * a
            h_sum += (env.unwrapped.scene["robot"].data.root_pos_w[:, 2] -
                      env.unwrapped.scene.terrain.env_origins[:, 2]) * a
            steps_alive += a
            alive = live

    s = steps_alive.clamp(min=1.0)
    avg_vx = vx_sum / s
    avg_h = h_sum / s
    survived = (steps_alive >= args_cli.steps - 1).float()

    print(f"\n=== 1.7 带载行走 (负载 +{args_cli.mass_add} kg, 指令 {args_cli.vx} m/s) ===")
    print(f"  质量注入: {'OK' if mass_applied else 'FAILED'}")
    print(f"  实际速度 中位: {avg_vx.median():.3f} m/s  (跟踪率 {avg_vx.median()/args_cli.vx*100:.1f}%)")
    print(f"  实际速度 均值: {avg_vx.mean():.3f} m/s")
    print(f"  离地高 中位:   {avg_h.median():.3f} m")
    print(f"  存活率:        {survived.mean():.3f}")

    result = {
        "test": "payload",
        "mass_add_kg": args_cli.mass_add,
        "mass_applied": mass_applied,
        "cmd_vx": args_cli.vx,
        "num_envs": n,
        "vx_median": round(float(avg_vx.median()), 3),
        "vx_mean": round(float(avg_vx.mean()), 3),
        "tracking_pct": round(float(avg_vx.median() / args_cli.vx * 100), 1),
        "height_median": round(float(avg_h.median()), 3),
        "survived": round(float(survived.mean()), 3),
    }
    return result


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # camera
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.env_index = args_cli.track_env
    env_cfg.viewer.eye = (2.2, 2.2, 1.3)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.2)

    # fixed command
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (args_cli.vx, args_cli.vx)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (1.0e9, 1.0e9)

    # checkpoint
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    print(f"[INFO]: Loading checkpoint: {resume_path}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, _md.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    if args_cli.test == "stop_distance":
        result = run_stop_distance(env, policy, env_cfg)
    elif args_cli.test == "payload":
        result = run_payload(env, policy, env_cfg)
    else:
        raise ValueError(f"Unknown test: {args_cli.test}")

    out_path = f"/tmp/test_{args_cli.tag}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[test] wrote {out_path}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
