"""Stair-climbing evaluation with fixed bottom spawn (same as training config).

Spawns robot at bottom-left corner facing centre, measures:
- at_centre: % of robots that reach the centre platform
- dz: world Z gain (should be positive if climbing)
"""

import argparse, json, os, sys, torch, time

sys.argv = [sys.argv[0]] + sys.argv[1:]

from isaaclab.app import AppLauncher
import cli_args

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Unitree-Go2-Velocity-Stairs-Privileged")
parser.add_argument("--headless", action="store_true", default=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--vx", type=float, default=0.8)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--tag", default="climb_eval")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
import isaaclab_tasks  # noqa
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from importlib import metadata as _md
import unitree_rl_lab.tasks  # noqa
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
                            use_fabric=True, entry_point_key="env_cfg_entry_point")
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    agent_cfg.resume = False

    # Override with play settings but KEEP training spawn
    env_cfg.scene.num_envs = args_cli.num_envs

    log_root = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    resume_path = retrieve_file_path(args_cli.checkpoint) if args_cli.checkpoint else None
    if not resume_path:
        from isaaclab_tasks.utils import get_checkpoint_path
        resume_path = get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)

    print(f"[climb_eval] checkpoint: {resume_path}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, _md.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    n = env.unwrapped.num_envs
    dev = env.unwrapped.device

    obs = env.get_observations()
    start_z = env.unwrapped.scene["robot"].data.root_pos_w[:, 2].clone()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    at_centre_count = torch.zeros(n, device=dev)

    with torch.inference_mode():
        for _ in range(args_cli.steps):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if isinstance(obs, tuple):
                obs = obs[0]
            # Check centre: within 2.5m of origin
            xy = env.unwrapped.scene["robot"].data.root_pos_w[:, :2]
            centre = env.unwrapped.scene.env_origins[:, :2]
            dist = torch.norm(xy - centre, dim=1)
            at_centre = (dist < 2.5) & alive
            at_centre_count += at_centre.float()
            alive = alive & ~dones.bool().flatten()

    end_z = env.unwrapped.scene["robot"].data.root_pos_w[:, 2]
    dz = end_z - start_z

    at_centre_frac = (at_centre_count > 0).float().mean()
    print(f"\n[climb_eval@{args_cli.tag}]")
    print(f"  at_centre (ever): {at_centre_frac:.3f}")
    print(f"  dz median: {dz.median():.3f} m")
    print(f"  dz max: {dz.max():.3f} m")
    print(f"  dz > 0: {(dz > 0).float().mean():.3f}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
