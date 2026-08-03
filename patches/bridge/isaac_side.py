# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab half of the SCAN-Planner bridge.

Runs one Go2 driven by the trained RL locomotion policy, carrying a ray-cast LiDAR, and
exchanges data with a ROS 2 node over ZeroMQ:

    publishes (PUB, port 5555)   base pose + twist, LiDAR point cloud in world frame
    subscribes (SUB, port 5556)  velocity command [vx, vy, wz]

Why ZeroMQ instead of Isaac Sim's own ROS 2 bridge: that bridge loads ROS 2 shared libraries
into the Isaac Sim process, so the ROS 2 build has to be ABI-compatible with the one NVIDIA
shipped. Our ROS 2 comes from RoboStack (conda-forge, no sudo), which is a different build.
Keeping the two in separate conda environments and passing bytes between them sidesteps that
entirely, and each half stays independently debuggable.

This replaces SCAN-Planner's own ``go2_kinematic_sim`` — the toy integrator that consumes
cmd_vel and emits a pose. Here the same interface is served by real articulated dynamics plus
the RL policy, so what the planner commands is what a real controller would have to achieve.

Topic contract taken from ``run.launch.py`` for the non-real path:
    /quad_0/body_pose            nav_msgs/Odometry
    /quad_0/lidar_pose           nav_msgs/Odometry
    /quad_0/cloud                sensor_msgs/PointCloud2, grid_map.cloud_is_world = True
    /quad_0/cmd_vel              geometry_msgs/Twist   (planner -> here)
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# cli_args lives next to the rsl_rl scripts, not here
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rsl_rl"))
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Isaac Lab side of the SCAN-Planner bridge.")
parser.add_argument("--task", type=str, default="Unitree-Go2-Velocity-Fast")
parser.add_argument("--pub_port", type=int, default=5555, help="ZMQ port this process publishes on")
parser.add_argument("--sub_port", type=int, default=5556, help="ZMQ port this process listens on")
parser.add_argument("--lidar_hz", type=float, default=10.0, help="point cloud publish rate")
parser.add_argument("--obstacles", type=int, default=12, help="number of static obstacle boxes (0 = empty)")
parser.add_argument("--arena", type=float, default=20.0, help="obstacle field half-extent (m)")
parser.add_argument("--seed_obs", type=int, default=0, help="obstacle layout seed")
parser.add_argument("--disable_fabric", action="store_true", default=False)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import time
import torch
import zmq
from importlib import metadata as _md

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def build_obstacles(env_cfg, n: int, half: float, seed: int) -> None:
    """Scatter static boxes for the LiDAR to see and the planner to route around.

    They have to be static: Isaac Lab's RayCaster warps the target meshes once at startup and
    does not track moving bodies, so a rigid-body obstacle would be invisible to the scan.
    """
    if n <= 0:
        return
    rng = np.random.default_rng(seed)
    for i in range(n):
        # keep a clear disc around the spawn so the robot does not start inside a box
        while True:
            x, y = rng.uniform(-half, half, size=2)
            if x * x + y * y > 9.0:
                break
        sx, sy = rng.uniform(0.6, 1.8, size=2)
        sz = float(rng.uniform(0.6, 1.6))
        setattr(
            env_cfg.scene,
            f"obstacle_{i}",
            AssetBaseCfg(
                prim_path=f"/World/obstacles/box_{i}",
                spawn=sim_utils.CuboidCfg(
                    size=(float(sx), float(sy), sz),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.35, 0.2)),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(float(x), float(y), sz / 2.0)),
            ),
        )


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=1,
        use_fabric=not args_cli.disable_fabric, entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # the planner owns the command now: no curricula, no resampling, no standing envs
    for name in ("terrain_levels", "lin_vel_cmd_levels", "ang_vel_cmd_levels"):
        if hasattr(env_cfg.curriculum, name):
            setattr(env_cfg.curriculum, name, None)
    cmd = env_cfg.commands.base_velocity
    if getattr(cmd, "heading_command", False):
        cmd.heading_command = False
    if hasattr(cmd, "rel_standing_envs"):
        cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (1.0e9, 1.0e9)
    # long episode: the planner drives, we do not want a time-out yanking the robot back
    env_cfg.episode_length_s = 1.0e6
    env_cfg.observations.policy.enable_corruption = False
    # one robot, and it must not be teleported by the push event mid-navigation
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None

    build_obstacles(env_cfg, args_cli.obstacles, args_cli.arena, args_cli.seed_obs)

    mesh_paths = ["/World/ground"] + (["/World/obstacles"] if args_cli.obstacles > 0 else [])
    env_cfg.scene.lidar = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.18)),
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=16,
            vertical_fov_range=(-15.0, 15.0),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=1.0,
        ),
        max_distance=20.0,
        debug_vis=False,
        mesh_prim_paths=mesh_paths,
    )

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = (
        retrieve_file_path(args_cli.checkpoint) if args_cli.checkpoint
        else get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
    )

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, _md.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    print(f"[isaac_side] checkpoint: {resume_path}", flush=True)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    base = env.unwrapped
    robot = base.scene["robot"]
    lidar = base.scene["lidar"]
    cmd_term = base.command_manager.get_term("base_velocity")
    step_dt = base.step_dt
    lidar_every = max(1, int(round((1.0 / args_cli.lidar_hz) / step_dt)))

    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.bind(f"tcp://127.0.0.1:{args_cli.pub_port}")
    sub = ctx.socket(zmq.SUB)
    sub.connect(f"tcp://127.0.0.1:{args_cli.sub_port}")
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.setsockopt(zmq.CONFLATE, 1)  # only the newest command matters
    print(f"[isaac_side] PUB tcp://127.0.0.1:{args_cli.pub_port}  "
          f"SUB tcp://127.0.0.1:{args_cli.sub_port}", flush=True)

    env.reset()
    obs = env.get_observations()
    if isinstance(obs, tuple):
        obs = obs[0]

    vx = vy = wz = 0.0
    last_cmd_t = time.time()
    step = 0
    t0 = time.time()

    with torch.inference_mode():
        while simulation_app.is_running():
            # --- newest velocity command from the planner ---------------------------------
            try:
                raw = sub.recv(flags=zmq.NOBLOCK)
                vx, vy, wz = np.frombuffer(raw, dtype=np.float32)[:3].tolist()
                last_cmd_t = time.time()
            except zmq.Again:
                pass
            # a planner that stops publishing must not leave the robot sprinting away
            if time.time() - last_cmd_t > 0.5:
                vx = vy = wz = 0.0
            cmd_term.vel_command_b[:, 0] = float(vx)
            cmd_term.vel_command_b[:, 1] = float(vy)
            cmd_term.vel_command_b[:, 2] = float(wz)

            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            if isinstance(obs, tuple):
                obs = obs[0]

            # --- state out -----------------------------------------------------------------
            pos = robot.data.root_pos_w[0].cpu().numpy().astype(np.float32)
            quat = robot.data.root_quat_w[0].cpu().numpy().astype(np.float32)   # wxyz
            lin = robot.data.root_lin_vel_w[0].cpu().numpy().astype(np.float32)
            ang = robot.data.root_ang_vel_w[0].cpu().numpy().astype(np.float32)

            send_cloud = (step % lidar_every) == 0
            if send_cloud:
                hits = lidar.data.ray_hits_w[0]
                finite = torch.isfinite(hits).all(dim=-1)
                # drop rays that hit nothing and the ones that land on the robot itself
                near = (hits[:, :2] - robot.data.root_pos_w[0, :2]).norm(dim=-1) > 0.35
                cloud = hits[finite & near].cpu().numpy().astype(np.float32)
            else:
                cloud = np.empty((0, 3), dtype=np.float32)

            header = np.array([time.time() - t0, cloud.shape[0], 1.0 if send_cloud else 0.0],
                              dtype=np.float64)
            pub.send_multipart([
                header.tobytes(),
                np.concatenate([pos, quat, lin, ang]).tobytes(),
                cloud.tobytes(),
            ])
            # log BEFORE incrementing: `cloud` belongs to the iteration just finished, and
            # the cloud is only recomputed every `lidar_every` steps. Logging after the
            # increment samples iterations where send_cloud was False and always prints 0 —
            # which is exactly how an entirely healthy LiDAR got misdiagnosed as broken.
            if step % 250 == 0:  # ~5 s of sim time
                yaw = np.degrees(np.arctan2(
                    2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                    1.0 - 2.0 * (quat[2] ** 2 + quat[3] ** 2)))
                print(f"[isaac_side] t={step*step_dt:7.1f}s  pos=({pos[0]:7.3f},{pos[1]:7.3f},"
                      f"{pos[2]:5.3f})  yaw={yaw:7.1f}deg  vel_w=({lin[0]:6.3f},{lin[1]:6.3f})"
                      f"  wz={ang[2]:6.3f}  cmd=({vx:5.2f},{vy:5.2f},{wz:5.2f})"
                      f"  cloud={cloud.shape[0]}", flush=True)
            step += 1

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
