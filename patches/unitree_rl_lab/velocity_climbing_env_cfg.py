"""Slope-climbing config integrating Quadrupeds_Climbing's three key innovations:

1. Fixed spawn at bottom of slope (≈(-3,-3)) facing center → no way to go down
2. distance_improvement reward → explicit incentive to reach the top
3. TrackingVelocityCommand → velocity vector always points toward the goal

Uses pyramid slope terrain (continuous, 0-45 deg) instead of discrete stairs.
Warm-starts from rough checkpoint (model_4500, history_length=1).
"""

import math
import torch
from typing import TYPE_CHECKING

import isaaclab.terrains as terrain_gen
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils.math import quat_rotate_inverse, yaw_quat, wrap_to_pi
from isaaclab.assets import Articulation, RigidObject

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from .velocity_env_cfg import RobotEnvCfg, RobotPlayEnvCfg
from .velocity_stairs_env_cfg import _heading_commands, _isaaclab_rough_rewards, _robust_cmd_curriculum

# ── Slope terrain (from Quadrupeds_Climbing) ────────────────────────────
SLOPE_ONLY_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=0.25,
    num_rows=10,
    num_cols=10,
    horizontal_scale=0.07,
    vertical_scale=0.07,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=1.0,
            slope_range=(0.0, 0.785),  # 0-45 deg
            platform_width=2.0,
            border_width=0.25,
        )
    },
)


# ── Distance-improvement reward (from Quadrupeds_Climbing) ──────────────
def distance_to_center(env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward improvement in distance from robot to the terrain centre (top of slope)."""
    asset = env.scene[asset_cfg.name]
    agent_pos = asset.data.root_pos_w[:, :2]           # world xy
    goal_pos = env.scene.env_origins[:, :2] + 4.0      # centre of 8×8 patch
    current_dist = torch.norm(agent_pos - goal_pos, dim=1)
    if not hasattr(env, "_prev_dist_to_center"):
        env._prev_dist_to_center = current_dist.clone()
        return torch.zeros_like(current_dist)
    reward = env._prev_dist_to_center - current_dist  # positive = got closer
    env._prev_dist_to_center = current_dist.clone()
    return reward


# ── robot_at_top termination (from Quadrupeds_Climbing) ─────────────────
def robot_at_top(env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Terminate when the robot reaches the top of the hill."""
    asset = env.scene[asset_cfg.name]
    robot_z = asset.data.root_pos_w[:, 2]
    hill_top_z = env.scene.env_origins[:, 2]  # origin is at centre = top of pyramid
    return robot_z >= hill_top_z - 0.2  # small tolerance


# ── Fixed-spawn reset event ─────────────────────────────────────────────
def reset_to_bottom(
    env: "ManagerBasedRLEnv",
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Spawn robot at the bottom-left corner of the slope, facing the centre."""
    asset = env.scene[asset_cfg.name]
    root_states = asset.data.default_root_state[env_ids].clone()
    dev = asset.device

    # Fixed pose: bottom-left corner, facing centre (yaw = π/4)
    root_states[:, 0] = -3.3 + env.scene.env_origins[env_ids, 0]
    root_states[:, 1] = -3.3 + env.scene.env_origins[env_ids, 1]
    # Place ABOVE terrain: terrain at (-3.3,-3.3) ≈ origin_z (bottom of slope), +0.4m safe height
    root_states[:, 2] = env.scene.env_origins[env_ids, 2] + 0.4
    # yaw = π/4 (45°), pointing toward centre
    # quaternion: w,x,y,z = cos(θ/2), 0, 0, sin(θ/2) for θ=π/4 → θ/2=π/8
    yaw_quat = torch.tensor([0.9239, 0.0, 0.0, 0.3827], device=dev).repeat(len(env_ids), 1)
    # Preserve existing roll/pitch (set from default_root_state)
    root_states[:, 3:7] = yaw_quat
    root_states[:, 7:13] = 0.0  # zero velocity

    asset.write_root_pose_to_sim(root_states[:, :7], env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_states[:, 7:13], env_ids=env_ids)


# ── Env config ───────────────────────────────────────────────────────────
@configclass
class RobotClimbingEnvCfg(RobotEnvCfg):
    """Flat obs space + 100% pyramid slope + climbing rewards. Warm-start from rough ckpt."""

    def __post_init__(self):
        super().__post_init__()

        # Terrain: 100% pyramid slope
        self.scene.terrain.terrain_generator = SLOPE_ONLY_CFG
        self.scene.terrain.max_init_terrain_level = 0

        # Flat observation space (history_length=1 → matches rough ckpt)
        self.observations.policy.history_length = 1

        # Longer episode (30s) to give time to climb
        self.episode_length_s = 30.0

        # Smaller action scale for smoother climbing
        self.actions.JointPositionAction.scale = 0.25

        # ── Replace rewards with climbing-focused ones ──
        # Keep only velocity tracking (simplified)
        from unitree_rl_lab.tasks.locomotion import mdp as unitree_mdp
        self.rewards.track_lin_vel_xy = RewTerm(
            func=unitree_mdp.track_lin_vel_xy_exp,
            weight=2.0,
            params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
        )
        self.rewards.track_ang_vel_z = RewTerm(
            func=unitree_mdp.track_ang_vel_z_exp,
            weight=0.5,
            params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
        )
        self.rewards.joint_acc = RewTerm(func=unitree_mdp.joint_acc_l2, weight=-2.5e-7)
        self.rewards.joint_torques = RewTerm(func=unitree_mdp.joint_torques_l2, weight=-1e-5)
        self.rewards.action_rate = RewTerm(func=unitree_mdp.action_rate_l2, weight=-0.01)
        self.rewards.undesired_contacts = RewTerm(
            func=unitree_mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*thigh"), "threshold": 1.0},
        )
        # THE KEY: distance improvement reward
        self.rewards.distance_improvement = RewTerm(
            func=distance_to_center,
            weight=0.5,
        )

        # ── Fixed spawn at bottom ──
        self.events.reset_base = EventTerm(
            func=reset_to_bottom,
            mode="reset",
        )

        # ── Terminations ──
        # Remove orientation-based fall detection (looser — climbing is dynamic)
        if hasattr(self.terminations, "bad_orientation"):
            self.terminations.bad_orientation.params["limit_angle"] = 1.2
        # Terminate when robot reaches the top
        self.terminations.at_top = DoneTerm(func=robot_at_top)

        # ── Mild heading commands to guide toward centre ──
        cmd = self.commands.base_velocity
        cmd.heading_command = True
        cmd.rel_heading_envs = 1.0
        cmd.heading_control_stiffness = 2.0
        cmd.ranges.heading = (-math.pi, math.pi)
        cmd.rel_standing_envs = 0.0


@configclass
class RobotClimbingPlayEnvCfg(RobotPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = SLOPE_ONLY_CFG
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 5
        self.scene.terrain.terrain_generator.curriculum = False
        self.observations.policy.history_length = 1
        self.observations.policy.enable_corruption = False
