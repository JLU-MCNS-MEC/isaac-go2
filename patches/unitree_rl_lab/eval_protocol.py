# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Standardised locomotion evaluation for the Go2 tasks.

Why this exists: the training log's ``Metrics/base_velocity/error_vel_xy`` is measured
against whatever command range the curriculum happens to have reached, on whatever terrain
level the curriculum happens to have settled on. Two runs are therefore not comparable, and
a run whose curriculum stalled looks *good* because it is being graded on an easy exam.

This script fixes the exam: curricula off, one known forward command, environments spread
evenly over every terrain difficulty level, one episode, and per-level reporting.

Reported per terrain level:
  vx        median achieved forward velocity while alive (m/s) — the headline number
  disp      median displacement from the spawn point over the episode (m)
  height    median base height (m); Go2 stands at ~0.32, ~0.13 means it is lying down
  upright   fraction of alive steps with the base roughly level
  survived  fraction of envs that reached the end of the episode

A crouched robot scores upright≈1.0 and survived≈1.0 while vx≈0 — that combination is a
failure, not a pass. Judge on vx and disp.
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Standardised evaluation of a Go2 locomotion policy.")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--vx", type=float, default=0.8, help="forced forward command (m/s)")
parser.add_argument("--vy", type=float, default=0.0, help="forced lateral command (m/s)")
parser.add_argument("--wz", type=float, default=0.0, help="forced yaw-rate command (rad/s)")
parser.add_argument("--noise", action="store_true", help="keep observation corruption on")
parser.add_argument(
    "--subterrain",
    type=str,
    default=None,
    help="keep only this sub-terrain (e.g. pyramid_stairs / pyramid_stairs_inv). Each difficulty"
    " row mixes sub-terrain types across its columns, so a per-level median silently blends"
    " ascending and descending stairs; isolating one separates 'cannot climb up' from"
    " 'cannot go down'.",
)
parser.add_argument(
    "--noise_scale",
    type=float,
    default=1.0,
    help="multiply every observation noise range (implies --noise). Use >1 to confirm the flag"
    " actually bites: a time-averaged metric over ~1000 steps absorbs zero-mean noise, so"
    " nominal noise legitimately shows no change and 'no change' alone proves nothing.",
)
parser.add_argument("--steps", type=int, default=1000, help="episode length in steps (1000 = 20 s)")
parser.add_argument("--rows", type=int, default=10, help="terrain difficulty levels to spread envs over")
parser.add_argument("--tag", type=str, default="eval")
parser.add_argument("--no_push", action="store_true", help="disable the push_robot event")
parser.add_argument(
    "--infinite_plane", action="store_true",
    help="replace the generated terrain with an unbounded ground plane. The generated flat"
    " terrain is only 8 m x 160 m plus a 20 m border, so a robot walking a straight line at"
    " 0.76 m/s reaches an edge in about 30-45 s — the same timescale as the observed 'falls'.",
)
parser.add_argument("--push_vel", type=float, default=None, help="override push magnitude (m/s)")
parser.add_argument(
    "--push_interval", type=str, default=None,
    help="override push interval as 'lo,hi' seconds. Denser pushes turn survival-fraction into a"
    " per-push failure probability, which has resolution where survival-fraction has none.",
)
parser.add_argument(
    "--tilt_limit", type=float, default=None,
    help="bad_orientation limit_angle (rad). The shipped 0.8 rad counts an instantaneous tilt as"
    " a fall even if the robot recovers, which is stricter than 'still upright at 600 s'.",
)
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
    # unitree_rl_lab tasks carry a play_env_cfg_entry_point; upstream Isaac Lab tasks do not
    # (they register a separate -Play- task id instead). Fall back so the same protocol can
    # score an Isaac Lab checkpoint against a unitree_rl_lab one.
    try:
        env_cfg = parse_env_cfg(
            args_cli.task,
            device=args_cli.device,
            num_envs=args_cli.num_envs,
            use_fabric=not args_cli.disable_fabric,
            entry_point_key="play_env_cfg_entry_point",
        )
    except (KeyError, ValueError, gym.error.Error):
        from isaaclab_tasks.utils import parse_env_cfg as isaaclab_parse_env_cfg

        env_cfg = isaaclab_parse_env_cfg(
            args_cli.task,
            device=args_cli.device,
            num_envs=args_cli.num_envs,
            use_fabric=not args_cli.disable_fabric,
        )
        print("[eval] using upstream Isaac Lab env_cfg_entry_point")
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # --- fix the exam -------------------------------------------------------------------
    if args_cli.infinite_plane:
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
        env_cfg.scene.terrain.max_init_terrain_level = None
        for name in ("terrain_levels",):
            if hasattr(env_cfg.curriculum, name):
                setattr(env_cfg.curriculum, name, None)
        print("[eval] terrain replaced with an unbounded plane")

    tg = env_cfg.scene.terrain.terrain_generator
    if tg is not None:
        # REQUIRED for the level -> difficulty mapping below to mean anything. With
        # curriculum=False (the TerrainGeneratorCfg default) each patch's difficulty is sampled
        # at random, so the row index carries no information and a per-level table is
        # meaningless — rows look identical because they *are* statistically identical.
        tg.curriculum = True
        if args_cli.subterrain:
            if args_cli.subterrain not in tg.sub_terrains:
                raise ValueError(f"unknown sub-terrain {args_cli.subterrain}; have {list(tg.sub_terrains)}")
            keep = tg.sub_terrains[args_cli.subterrain]
            keep.proportion = 1.0
            tg.sub_terrains = {args_cli.subterrain: keep}
            print(f"[eval] sub-terrain restricted to {args_cli.subterrain}")
        tg.num_rows = args_cli.rows
        tg.num_cols = 20
        # spread spawns over every difficulty level instead of clustering at the easy end
        env_cfg.scene.terrain.max_init_terrain_level = args_cli.rows - 1
    # curricula off: terrain level and command range must not drift during the measurement
    for name in ("terrain_levels", "lin_vel_cmd_levels", "ang_vel_cmd_levels"):
        if hasattr(env_cfg.curriculum, name):
            setattr(env_cfg.curriculum, name, None)
    # one known command, held for the whole episode, no standing envs
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (args_cli.vx, args_cli.vx)
    cmd.ranges.lin_vel_y = (args_cli.vy, args_cli.vy)
    cmd.ranges.ang_vel_z = (args_cli.wz, args_cli.wz)
    if hasattr(cmd, "rel_standing_envs"):
        cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (1.0e9, 1.0e9)
    # a heading command would override the yaw rate we are trying to hold
    if getattr(cmd, "heading_command", False):
        cmd.heading_command = False
    env_cfg.episode_length_s = args_cli.steps * env_cfg.sim.dt * env_cfg.decimation
    # --- disturbance knobs -----------------------------------------------------------------
    if hasattr(env_cfg.events, "push_robot") and env_cfg.events.push_robot is not None:
        if args_cli.no_push:
            env_cfg.events.push_robot = None
        else:
            if args_cli.push_vel is not None:
                v = args_cli.push_vel
                env_cfg.events.push_robot.params["velocity_range"] = {"x": (-v, v), "y": (-v, v)}
            if args_cli.push_interval is not None:
                lo, hi = (float(x) for x in args_cli.push_interval.split(","))
                env_cfg.events.push_robot.interval_range_s = (lo, hi)
    if args_cli.tilt_limit is not None and hasattr(env_cfg.terminations, "bad_orientation"):
        env_cfg.terminations.bad_orientation.params["limit_angle"] = args_cli.tilt_limit

    # observation noise off by default — this is a measurement, not a robustness test
    use_noise = bool(args_cli.noise) or args_cli.noise_scale != 1.0
    env_cfg.observations.policy.enable_corruption = use_noise
    if use_noise and args_cli.noise_scale != 1.0:
        scaled = []
        for name, term in env_cfg.observations.policy.__dict__.items():
            noise = getattr(term, "noise", None)
            if noise is None:
                continue
            for attr in ("n_min", "n_max", "mean", "std"):
                if hasattr(noise, attr):
                    setattr(noise, attr, getattr(noise, attr) * args_cli.noise_scale)
            scaled.append(name)
        print(f"[eval] noise x{args_cli.noise_scale} applied to: {scaled}")

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, _md.version("rsl-rl-lib"))
    if not hasattr(agent_cfg, "class_name") or agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        from rsl_rl.runners import DistillationRunner

        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    print(f"[eval] checkpoint: {resume_path}")
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    base = env.unwrapped
    robot = base.scene["robot"]
    n = base.num_envs
    dev = base.device
    # on pyramid stairs the terrain under the robot moves, so absolute world Z says nothing
    # about posture. Use the ray-caster to get height above the ground directly.
    scanner = base.scene["height_scanner"] if "height_scanner" in base.scene.sensors else None

    def base_height():
        if scanner is None:
            return robot.data.root_pos_w[:, 2]
        ground = scanner.data.ray_hits_w[..., 2]
        ground = torch.nan_to_num(ground, nan=0.0, posinf=0.0, neginf=0.0).median(dim=1).values
        return robot.data.root_pos_w[:, 2] - ground

    # reset explicitly so start_xy is a real spawn position, not the pre-physics default
    env.reset()
    obs = env.get_observations()
    if isinstance(obs, tuple):
        obs = obs[0]

    # terrain difficulty level each env was spawned on (constant: curriculum is off)
    if hasattr(base.scene.terrain, "terrain_levels") and base.scene.terrain.terrain_levels is not None:
        levels = base.scene.terrain.terrain_levels.clone()
    else:
        levels = torch.zeros(n, dtype=torch.long, device=dev)

    # startup randomisation draws: if survival correlates with these, the population hazard is
    # heterogeneity across robots rather than a per-robot failure mode, and the 600 s survivors
    # are simply the lucky draws.
    try:
        mat = robot.root_physx_view.get_material_properties().to(dev)   # [N, bodies, 3]
        fric_static = mat[..., 0].mean(dim=1)
    except Exception as exc:  # pragma: no cover
        print(f"[eval] could not read friction draws: {exc}")
        fric_static = torch.full((n,), float("nan"), device=dev)
    try:
        masses = robot.root_physx_view.get_masses().to(dev)
        total_mass = masses.sum(dim=1)
    except Exception as exc:  # pragma: no cover
        print(f"[eval] could not read mass draws: {exc}")
        total_mass = torch.full((n,), float("nan"), device=dev)

    # tilt angle from the projected gravity z component; also the peak reached while alive
    max_tilt = torch.zeros(n, device=dev)
    fell_by_contact = torch.zeros(n, dtype=torch.bool, device=dev)

    start_xy = robot.data.root_pos_w[:, :2].clone()
    # world Z travelled: the only reliable way to tell "climbed up" from "went down".
    # Sub-terrain names do not settle it — pyramid vs inverted-pyramid differ in which of the
    # centre platform / outer border is the high side, so measure instead of assuming.
    start_z = robot.data.root_pos_w[:, 2].clone()
    last_z = start_z.clone()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    steps_alive = torch.zeros(n, device=dev)
    vx_sum = torch.zeros(n, device=dev)
    vy_sum = torch.zeros(n, device=dev)
    wz_sum = torch.zeros(n, device=dev)
    h_sum = torch.zeros(n, device=dev)
    up_sum = torch.zeros(n, device=dev)
    last_xy = start_xy.clone()
    prev_xy = start_xy.clone()
    path_len = torch.zeros(n, device=dev)
    yaw_sum = torch.zeros(n, device=dev)

    with torch.inference_mode():
        for _ in range(args_cli.steps):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if isinstance(obs, tuple):
                obs = obs[0]
            # On a step that terminates, env.step() has ALREADY reset the env, so every
            # buffer read here is the *post-reset* state — the robot has been teleported
            # back to a spawn point. Recording that as the end of the trajectory turns a
            # 3 m walk into a 0.4 m one and adds a phantom teleport to the path length.
            # So accumulate only for envs that were alive and did not reset on this step.
            live = alive & ~dones.bool().flatten()
            a = live.float()
            vx_sum += robot.data.root_lin_vel_b[:, 0] * a
            vy_sum += robot.data.root_lin_vel_b[:, 1] * a
            wz_sum += robot.data.root_ang_vel_b[:, 2] * a
            h_sum += base_height() * a
            # projected gravity z near -1 means the base is level
            up_sum += (robot.data.projected_gravity_b[:, 2] < -0.9).float() * a
            tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
            max_tilt = torch.where(live, torch.maximum(max_tilt, tilt), max_tilt)
            steps_alive += a
            cur_xy = robot.data.root_pos_w[:, :2]
            # path length distinguishes "walked 15 m in a circle" from "never moved";
            # net displacement alone cannot
            path_len += torch.norm(cur_xy - prev_xy, dim=1) * a
            yaw_sum += robot.data.root_ang_vel_b[:, 2] * a
            keep = live.unsqueeze(1)
            prev_xy = torch.where(keep, cur_xy, prev_xy)
            last_xy = torch.where(keep, cur_xy, last_xy)
            last_z = torch.where(live, robot.data.root_pos_w[:, 2], last_z)
            alive = live

    s = steps_alive.clamp(min=1.0)
    per_env = {
        "level": levels.float(),
        "vx": vx_sum / s,
        "vy": vy_sum / s,
        "wz": wz_sum / s,
        "disp": torch.norm(last_xy - start_xy, dim=1),
        "dz": last_z - start_z,
        "height": h_sum / s,
        "upright": up_sum / s,
        # the final step always reports done (time-out), so "reached the end" is steps_alive,
        # not the alive flag
        "survived": (steps_alive >= args_cli.steps - 1).float(),  # -1: final step is the time-out
        "alive_steps": steps_alive,
        "max_tilt": max_tilt,
        "friction": fric_static,
        "mass": total_mass,
        "path": path_len,
        "yaw": yaw_sum / s,
    }

    def med(t, mask):
        return float(t[mask].median()) if bool(mask.any()) else float("nan")

    print("\n" + "=" * 78)
    print(f"task={args_cli.task}  ckpt={os.path.basename(resume_path)}  envs={n}  cmd_vx={args_cli.vx}")
    print("=" * 78)
    print(
        f"{'level':>5} {'stepH(m)':>9} {'n':>4} {'vx':>7} {'disp':>7} {'height':>7}"
        f" {'upright':>8} {'path':>7} {'yaw':>7} {'aliveStp':>9} {'survived':>9}"
    )
    rows = []
    for lv in range(int(levels.max()) + 1):
        m = levels == lv
        if not bool(m.any()):
            continue
        # TerrainGenerator with curriculum=True: difficulty = (row + eta)/num_rows scaled into
        # difficulty_range, eta ~ U(0,1). Report the row midpoint.
        # STAIRS_TERRAIN_CFG step_height_range = (0.05, 0.23).
        step_h = 0.05 + ((lv + 0.5) / max(args_cli.rows, 1)) * 0.18
        row = {
            "level": lv,
            "step_height": round(step_h, 3),
            "n": int(m.sum()),
            "vx": round(med(per_env["vx"], m), 3),
            "vy": round(med(per_env["vy"], m), 3),
            "wz": round(med(per_env["wz"], m), 3),
            "disp": round(med(per_env["disp"], m), 2),
            "height": round(med(per_env["height"], m), 3),
            "upright": round(med(per_env["upright"], m), 3),
            "survived": round(float(per_env["survived"][m].mean()), 3),
            "alive_steps": round(med(per_env["alive_steps"], m), 1),
            "path": round(med(per_env["path"], m), 2),
            "dz": round(med(per_env["dz"], m), 3),
            "yaw": round(med(per_env["yaw"], m), 3),
        }
        rows.append(row)
        print(
            f"{lv:>5} {step_h:>9.3f} {row['n']:>4} {row['vx']:>7.3f} {row['disp']:>7.2f}"
            f" {row['height']:>7.3f} {row['upright']:>8.3f} {row['path']:>7.2f}"
            f" {row['yaw']:>7.3f} {row['alive_steps']:>9.1f} {row['survived']:>9.3f}"
        )
    allm = torch.ones_like(levels, dtype=torch.bool)
    overall = {
        "vx": round(med(per_env["vx"], allm), 3),
        "vy": round(med(per_env["vy"], allm), 3),
        "wz": round(med(per_env["wz"], allm), 3),
        "disp": round(med(per_env["disp"], allm), 2),
        "height": round(med(per_env["height"], allm), 3),
        "upright": round(med(per_env["upright"], allm), 3),
        "survived": round(float(per_env["survived"].mean()), 3),
        "alive_steps": round(med(per_env["alive_steps"], allm), 1),
        "path": round(med(per_env["path"], allm), 2),
        "dz": round(med(per_env["dz"], allm), 3),
        "yaw": round(med(per_env["yaw"], allm), 3),
    }
    print("-" * 78)
    print(
        f"{'ALL':>5} {'':>9} {n:>4} {overall['vx']:>7.3f} {overall['disp']:>7.2f}"
        f" {overall['height']:>7.3f} {overall['upright']:>8.3f} {overall['path']:>7.2f}"
        f" {overall['yaw']:>7.3f} {overall['alive_steps']:>9.1f} {overall['survived']:>9.3f}"
    )
    print("=" * 78)

    # per-env arrays so an anomalous aggregate can be checked instead of trusted
    dump = {k: [round(float(x), 4) for x in v.tolist()] for k, v in per_env.items()}
    for k in ("disp", "vx", "path"):
        q = torch.tensor(dump[k])
        print(f"[dist] {k:5s} min={q.min():.3f} p25={q.quantile(0.25):.3f} p50={q.median():.3f}"
              f" p75={q.quantile(0.75):.3f} max={q.max():.3f}")

    out = f"/tmp/eval_{args_cli.tag}.json"
    with open(out, "w") as f:
        json.dump(
            {
                "task": args_cli.task,
                "checkpoint": resume_path,
                "cmd_vx": args_cli.vx,
                "cmd_vy": args_cli.vy,
                "cmd_wz": args_cli.wz,
                "subterrain": args_cli.subterrain,
                "noise": use_noise,
                "noise_scale": args_cli.noise_scale if use_noise else 0.0,
                "num_envs": n,
                "steps": args_cli.steps,
                "per_level": rows,
                "overall": overall,
                "per_env": dump,
                "push": None if args_cli.no_push else {
                    "vel": args_cli.push_vel, "interval": args_cli.push_interval},
                "tilt_limit": args_cli.tilt_limit,
            },
            f,
            indent=2,
        )
    print(f"[eval] wrote {out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
