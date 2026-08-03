"""Minimal probe: does the ray-cast LiDAR return anything, and what does it hit?

Built because the bridge's point cloud came out empty (cloud=0 every frame), which starved
SCAN-Planner's occupancy grid and left it emitting a degenerate spin-in-place command.
Prints raw hit statistics rather than guessing at the cause.
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rsl_rl"))
import cli_args  # isort: skip

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Unitree-Go2-Velocity-Fast")
parser.add_argument("--alignment", type=str, default="yaw", help="ray_alignment: yaw | base | world")
parser.add_argument("--vfov_lo", type=float, default=-15.0)
parser.add_argument("--vfov_hi", type=float, default=15.0)
parser.add_argument("--zoff", type=float, default=0.18)
parser.add_argument("--disable_fabric", action="store_true", default=False)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab.sensors import RayCasterCfg, patterns

import isaaclab_tasks  # noqa: F401
import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=1,
        use_fabric=not args_cli.disable_fabric, entry_point_key="play_env_cfg_entry_point",
    )
    env_cfg.episode_length_s = 1.0e6
    env_cfg.scene.lidar = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, args_cli.zoff)),
        ray_alignment=args_cli.alignment,
        pattern_cfg=patterns.LidarPatternCfg(
            channels=16,
            vertical_fov_range=(args_cli.vfov_lo, args_cli.vfov_hi),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=4.0,
        ),
        max_distance=20.0,
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    robot = base.scene["robot"]
    lidar = base.scene["lidar"]

    print(f"\n[probe] alignment={args_cli.alignment} vfov=({args_cli.vfov_lo},{args_cli.vfov_hi})"
          f" zoff={args_cli.zoff}", flush=True)
    print(f"[probe] terrain prim: {env_cfg.scene.terrain.prim_path}  "
          f"type={env_cfg.scene.terrain.terrain_type}", flush=True)

    env.reset()
    with torch.inference_mode():
        for i in range(60):
            env.step(torch.zeros(base.num_envs, base.action_manager.total_action_dim,
                                 device=base.device))
            if i != 59:
                continue
            hits = lidar.data.ray_hits_w[0]
            starts = lidar.data.pos_w[0]
            finite = torch.isfinite(hits).all(dim=-1)
            n_all, n_fin = hits.shape[0], int(finite.sum())
            print(f"[probe] rays={n_all}  finite_hits={n_fin} ({100.0*n_fin/n_all:.1f}%)", flush=True)
            print(f"[probe] sensor_pos_w = {starts.tolist()}", flush=True)
            print(f"[probe] robot base z = {float(robot.data.root_pos_w[0,2]):.3f}", flush=True)
            if n_fin:
                h = hits[finite]
                d = (h - starts).norm(dim=-1)
                print(f"[probe] hit range  min={float(d.min()):.2f}  med={float(d.median()):.2f}"
                      f"  max={float(d.max()):.2f}", flush=True)
                print(f"[probe] hit z      min={float(h[:,2].min()):.3f}"
                      f"  max={float(h[:,2].max()):.3f}", flush=True)
            else:
                print("[probe] no finite hits at all", flush=True)
                print(f"[probe] raw sample: {hits[:3].tolist()}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
