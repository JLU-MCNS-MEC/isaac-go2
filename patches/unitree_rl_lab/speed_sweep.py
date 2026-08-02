# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity step-response sweep for a locomotion policy.

``eval_protocol.py`` holds one command for a whole episode, which answers "does it track this
speed" but says nothing about *how* it gets there. This script steps the command through a
schedule and logs the response, so the questions it answers are:

  - what is the actual top speed, as opposed to the top *commanded* speed the policy was
    trained on (Unitree caps the Go2 task at 1.0 m/s; the hardware is rated 2.5-5 m/s
    depending on variant, so the training range is not the machine's limit)
  - steady-state error at each setpoint
  - rise time and overshoot on each transition, i.e. whether the tracking is smooth or whether
    the policy lurches
  - whether posture holds up as speed increases (base height, roll/pitch rate)

The command is written straight into the command term's buffer every step, bypassing the
resampler, so the schedule is exact. That also bypasses ``limit_ranges``, which is what allows
probing past the trained 1.0 m/s ceiling.
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Velocity step-response sweep.")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--task", type=str, default="Unitree-Go2-Velocity")
parser.add_argument(
    "--setpoints",
    type=str,
    default="0.0,0.25,0.5,0.75,1.0,1.25,1.5,2.0,1.0,0.3,0.0",
    help="comma-separated forward speeds (m/s), held in order",
)
parser.add_argument("--hold", type=float, default=4.0, help="seconds to hold each setpoint")
parser.add_argument("--noise", action="store_true", help="keep observation corruption on")
parser.add_argument("--tag", type=str, default="sweep")
parser.add_argument("--disable_fabric", action="store_true", default=False)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import json
import os
import torch
from importlib import metadata as _md

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def main():
    setpoints = [float(x) for x in args_cli.setpoints.split(",")]

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    for name in ("terrain_levels", "lin_vel_cmd_levels", "ang_vel_cmd_levels"):
        if hasattr(env_cfg.curriculum, name):
            setattr(env_cfg.curriculum, name, None)
    cmd = env_cfg.commands.base_velocity
    if getattr(cmd, "heading_command", False):
        cmd.heading_command = False
    if hasattr(cmd, "rel_standing_envs"):
        cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.observations.policy.enable_corruption = bool(args_cli.noise)

    step_dt = env_cfg.sim.dt * env_cfg.decimation
    hold_steps = int(round(args_cli.hold / step_dt))
    total_steps = hold_steps * len(setpoints)
    env_cfg.episode_length_s = (total_steps + 10) * step_dt  # never time out mid-sweep

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = (
        retrieve_file_path(args_cli.checkpoint)
        if args_cli.checkpoint
        else get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    )

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, _md.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    print(f"[sweep] checkpoint: {resume_path}")
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    base = env.unwrapped
    robot = base.scene["robot"]
    cmd_term = base.command_manager.get_term("base_velocity")

    env.reset()
    obs = env.get_observations()
    if isinstance(obs, tuple):
        obs = obs[0]

    series = []  # (t, cmd, median vx, median |vy|, median |wz|, median height, median |pitch rate|)
    with torch.inference_mode():
        for i in range(total_steps):
            target = setpoints[i // hold_steps]
            # write the command directly: exact schedule, and not clipped by limit_ranges
            cmd_term.vel_command_b[:, 0] = target
            cmd_term.vel_command_b[:, 1] = 0.0
            cmd_term.vel_command_b[:, 2] = 0.0

            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            if isinstance(obs, tuple):
                obs = obs[0]

            v = robot.data.root_lin_vel_b
            w = robot.data.root_ang_vel_b
            # joint speed vs the actuator's torque-speed curve is what decides whether the top
            # speed is a training-range limit or a hardware-model limit
            jv = robot.data.joint_vel.abs()
            series.append(
                (
                    round(i * step_dt, 3),
                    target,
                    float(v[:, 0].median()),
                    float(v[:, 1].abs().median()),
                    float(w[:, 2].abs().median()),
                    float(robot.data.root_pos_w[:, 2].median()),
                    float(w[:, 1].abs().median()),
                    float(jv.max(dim=1).values.median()),   # per-env peak joint speed, median
                    float(jv.mean()),
                    float(robot.data.applied_torque.abs().max(dim=1).values.median()),
                )
            )

    # ---- per-setpoint summary -----------------------------------------------------------
    print("\n" + "=" * 96)
    print(f"task={args_cli.task}  ckpt={os.path.basename(resume_path)}  envs={base.num_envs}"
          f"  hold={args_cli.hold}s  noise={bool(args_cli.noise)}")
    print("=" * 96)
    print(f"{'指令':>7}{'稳态vx':>9}{'误差':>8}{'跟踪率':>8}{'上升时间':>10}{'超调':>8}"
          f"{'|vy|':>7}{'|wz|':>7}{'离地高':>8}{'|俯仰率|':>9}{'关节转速':>9}{'峰值力矩':>9}")
    print("-" * 96)
    rows = []
    for k, sp in enumerate(setpoints):
        seg = series[k * hold_steps : (k + 1) * hold_steps]
        tail = seg[hold_steps // 2 :]  # settled half
        ss = sum(s[2] for s in tail) / len(tail)
        peak = max(s[2] for s in seg)
        prev_ss = rows[-1]["steady"] if rows else 0.0
        # rise time: first time the response covers 90% of the commanded change
        rise = None
        if abs(sp - prev_ss) > 0.05:
            thresh = prev_ss + 0.9 * (sp - prev_ss)
            for j, s in enumerate(seg):
                if (s[2] >= thresh) if sp > prev_ss else (s[2] <= thresh):
                    rise = round(j * step_dt, 2)
                    break
        over = round(peak - sp, 3) if sp > prev_ss and peak > sp else 0.0
        row = {
            "cmd": sp,
            "steady": round(ss, 3),
            "err": round(ss - sp, 3),
            "ratio": round(ss / sp, 3) if sp > 1e-6 else None,
            "rise_s": rise,
            "overshoot": over,
            "vy": round(sum(s[3] for s in tail) / len(tail), 3),
            "wz": round(sum(s[4] for s in tail) / len(tail), 3),
            "height": round(sum(s[5] for s in tail) / len(tail), 3),
            "pitch_rate": round(sum(s[6] for s in tail) / len(tail), 3),
            "jvel_peak": round(sum(s[7] for s in tail) / len(tail), 2),
            "jvel_mean": round(sum(s[8] for s in tail) / len(tail), 2),
            "torque_peak": round(sum(s[9] for s in tail) / len(tail), 2),
        }
        rows.append(row)
        rt = f"{rise:.2f}s" if rise is not None else "—"
        rr = f"{row['ratio']*100:.0f}%" if row["ratio"] is not None else "—"
        print(f"{sp:>7.2f}{row['steady']:>9.3f}{row['err']:>+8.3f}{rr:>8}{rt:>10}{over:>8.3f}"
              f"{row['vy']:>7.3f}{row['wz']:>7.3f}{row['height']:>8.3f}{row['pitch_rate']:>9.3f}"
              f"{row['jvel_peak']:>9.2f}{row['torque_peak']:>9.2f}")
    print("=" * 96)

    out = f"/tmp/sweep_{args_cli.tag}.json"
    with open(out, "w") as f:
        json.dump({"task": args_cli.task, "checkpoint": resume_path, "hold_s": args_cli.hold,
                   "noise": bool(args_cli.noise), "per_setpoint": rows, "series": series}, f)
    print(f"[sweep] wrote {out}  ({len(series)} samples)")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
