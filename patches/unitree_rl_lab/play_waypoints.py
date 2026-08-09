# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-robot playback with waypoint sequences — for judging gait over longer distances.

Usage:
  python scripts/rsl_rl/play_waypoints.py --task Unitree-Go2-Velocity --headless \\
    --checkpoint <ckpt> --video --video_length 1200 \\
    --waypoints "0.8,0,0,400;0,0,1.0,200;0.8,0,0,400;0,0.5,0,200" \\
    --kit_args "..."
"""

import argparse

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Play a checkpoint with a sequence of velocity waypoints.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=1200, help="total video steps")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument(
    "--waypoints",
    type=str,
    default="0.8,0,0,600",
    help="semicolon-separated 'vx,vy,wz,steps' segments, e.g. '0.8,0,0,400;0,0,1.0,200'",
)
parser.add_argument("--track_env", type=int, default=0)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from importlib import metadata as _md

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def parse_waypoints(spec: str):
    """Parse 'vx,vy,wz,steps;...' into a list of (vx, vy, wz, steps) tuples."""
    segments = []
    total = 0
    for seg in spec.split(";"):
        parts = seg.strip().split(",")
        if len(parts) != 4:
            raise ValueError(f"waypoint segment '{seg}' must have exactly 4 fields: vx,vy,wz,steps")
        vx, vy, wz, n = float(parts[0]), float(parts[1]), float(parts[2]), int(parts[3])
        total += n
        segments.append((vx, vy, wz, n))
    return segments, total


def main():
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # --- camera follows the robot -------------------------------------------------------
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.env_index = args_cli.track_env
    env_cfg.viewer.eye = (2.2, 2.2, 1.3)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.2)

    # --- waypoints --------------------------------------------------------------------
    waypoints, total_wp_steps = parse_waypoints(args_cli.waypoints)
    # Build a step → (vx, vy, wz) lookup: an array of length total_wp_steps
    cmd_schedule = []
    for vx, vy, wz, n in waypoints:
        cmd_schedule.extend([(vx, vy, wz)] * n)

    # If video_length > total_wp_steps, pad with the last waypoint
    video_len = args_cli.video_length
    if video_len > total_wp_steps:
        last = cmd_schedule[-1]
        cmd_schedule.extend([last] * (video_len - total_wp_steps))
    else:
        video_len = total_wp_steps

    print(f"[waypoints] {len(waypoints)} segments, {total_wp_steps} steps total, video_len={video_len}")
    for i, (vx, vy, wz, n) in enumerate(waypoints):
        print(f"  [{i}] vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f}  × {n} steps ({n*0.02:.1f}s)")

    # --- initial command (will be overridden each step by the schedule) ----------------
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (0.0, 0.0)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (1.0e9, 1.0e9)
    if getattr(cmd, "heading_command", False):
        cmd.heading_command = False

    # --- checkpoint -------------------------------------------------------------------
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)

    # --- env --------------------------------------------------------------------------
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play_waypoints"),
            "step_trigger": lambda step: step == 0,
            "video_length": video_len,
            "disable_logger": True,
        }
        print("[INFO] Recording video.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading checkpoint: {resume_path}")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, _md.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # --- export -----------------------------------------------------------------------
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    if hasattr(runner, "export_policy_to_jit"):
        runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
        runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # --- main loop --------------------------------------------------------------------
    obs = env.get_observations()
    timestep = 0

    # Get a handle to the base velocity command tensor so we can overwrite it each step.
    cmd_term = env.unwrapped.command_manager._terms.get("base_velocity")
    if cmd_term is None:
        # Try the first available term
        cmd_term = list(env.unwrapped.command_manager._terms.values())[0]
        print(f"[waypoints] using command term: {list(env.unwrapped.command_manager._terms.keys())[0]}")

    while simulation_app.is_running():
        start_time = time.time()

        # Overwrite the velocity command for this step
        if timestep < len(cmd_schedule):
            vx, vy, wz = cmd_schedule[timestep]
            cmd_tensor = cmd_term.command
            cmd_tensor[:, 0] = vx
            cmd_tensor[:, 1] = vy
            cmd_tensor[:, 2] = wz

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

        timestep += 1
        if args_cli.video and timestep >= video_len:
            break

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
