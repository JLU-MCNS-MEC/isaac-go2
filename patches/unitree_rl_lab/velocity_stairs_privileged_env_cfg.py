"""Stair-climbing with privileged height scanner in critic.

Key design:
  - Actor: 45 dims (blind, matches climbing checkpoint → warm-start)
  - Critic: policy + height scan + base velocity (privileged terrain info)
  - Terrain: ascending stairs only, fixed spawn at bottom
  - Reward: distance improvement (reward getting closer to centre)
  - Heading commands toward centre

Warm-starts from climbing policy (model_5100, at_top=100%).
"""

import math
import torch
from typing import TYPE_CHECKING

import isaaclab.terrains as terrain_gen
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainGeneratorCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from .velocity_env_cfg import RobotEnvCfg, RobotPlayEnvCfg, ObservationsCfg
from unitree_rl_lab.tasks.locomotion import mdp

# ── Stairs-only terrain (ascending, from STAIRS_TERRAIN_CFG) ──────────
STAIRS_ASCENDING_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        # Ascending stairs only (no inverted), platform small so can't avoid
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.6,
            step_height_range=(0.01, 0.12),  # very gentle: 1cm→12cm, bridge from slopes
            step_width=0.3,
            platform_width=0.5,              # tiny platform → can't avoid stairs
            border_width=1.0,
            holes=False,
        ),
        # Keep some flat for very first levels
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),
        # Some random rough for variety
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2, noise_range=(0.01, 0.04), noise_step=0.01, border_width=0.25
        ),
    },
)


# ── Privileged observations ──────────────────────────────────────────
@configclass
class ObservationsWithPrivilegeCfg(ObservationsCfg):
    """Adds privileged critic observations: height scan + base velocity."""

    @configclass
    class PrivilegedCfg(ObsGroup):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    privileged: PrivilegedCfg = PrivilegedCfg()


# ── Reward / termination helpers ─────────────────────────────────────
def distance_to_center(env, asset_cfg=SceneEntityCfg("robot")):
    """Reward improvement in distance to terrain centre (top of stairs)."""
    asset = env.scene[asset_cfg.name]
    agent_pos = asset.data.root_pos_w[:, :2]
    goal_pos = env.scene.env_origins[:, :2]  # centre of patch
    # Use env_origins directly since centre = spawn origin for stairs terrain
    current_dist = torch.norm(agent_pos - goal_pos, dim=1)
    if not hasattr(env, "_prev_dist_stairs"):
        env._prev_dist_stairs = current_dist.clone()
        return torch.zeros_like(current_dist)
    reward = env._prev_dist_stairs - current_dist
    env._prev_dist_stairs = current_dist.clone()
    return reward


def robot_at_centre(env, asset_cfg=SceneEntityCfg("robot")):
    """Terminate when robot reaches the centre platform (top of stairs)."""
    asset = env.scene[asset_cfg.name]
    robot_xy = asset.data.root_pos_w[:, :2]
    centre_xy = env.scene.env_origins[:, :2]
    dist = torch.norm(robot_xy - centre_xy, dim=1)
    # Reached centre if within 2.5m of origin
    return dist < 2.5


def reset_to_bottom_stairs(env, env_ids, asset_cfg=SceneEntityCfg("robot")):
    """Spawn at bottom-left corner, facing centre."""
    asset = env.scene[asset_cfg.name]
    root_states = asset.data.default_root_state[env_ids].clone()
    dev = asset.device

    root_states[:, 0] = -3.5 + env.scene.env_origins[env_ids, 0]
    root_states[:, 1] = -3.5 + env.scene.env_origins[env_ids, 1]
    root_states[:, 2] = env.scene.env_origins[env_ids, 2] + 0.4
    yaw_quat = torch.tensor([0.9239, 0.0, 0.0, 0.3827], device=dev).repeat(len(env_ids), 1)
    root_states[:, 3:7] = yaw_quat
    root_states[:, 7:13] = 0.0

    asset.write_root_pose_to_sim(root_states[:, :7], env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_states[:, 7:13], env_ids=env_ids)


# ── Env config ───────────────────────────────────────────────────────
@configclass
class RobotStairsPrivilegedEnvCfg(RobotEnvCfg):
    """Privileged critic stairs config. Actor stays blind (45 dims → warm-start)."""

    observations: ObservationsWithPrivilegeCfg = ObservationsWithPrivilegeCfg()

    def __post_init__(self):
        super().__post_init__()

        # Terrain: ascending stairs + flat + rough
        self.scene.terrain.terrain_generator = STAIRS_ASCENDING_CFG
        self.scene.terrain.max_init_terrain_level = 0

        # Match climbing checkpoint observation dims
        self.observations.policy.history_length = 1

        # Longer episode (30s)
        self.episode_length_s = 30.0

        # Replace rewards with climbing-focused set
        self.rewards.track_lin_vel_xy = RewTerm(
            func=mdp.track_lin_vel_xy_exp, weight=2.0,
            params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
        )
        self.rewards.track_ang_vel_z = RewTerm(
            func=mdp.track_ang_vel_z_exp, weight=0.5,
            params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
        )
        self.rewards.joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
        self.rewards.joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1e-5)
        self.rewards.action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts, weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*thigh"), "threshold": 1.0},
        )
        # THE KEY: distance improvement to centre
        self.rewards.distance_improvement = RewTerm(func=distance_to_center, weight=1.0)

        # Fixed spawn at bottom
        self.events.reset_base = EventTerm(func=reset_to_bottom_stairs, mode="reset")

        # Terminations — NO at_centre: let episodes run full length for more training data
        if hasattr(self.terminations, "bad_orientation"):
            self.terminations.bad_orientation.params["limit_angle"] = 1.2
        # at_centre removed: early termination cuts training data and stalls curriculum

        # Heading commands toward centre
        cmd = self.commands.base_velocity
        cmd.heading_command = True
        cmd.rel_heading_envs = 1.0
        cmd.heading_control_stiffness = 2.0
        cmd.ranges.heading = (-math.pi, math.pi)
        cmd.rel_standing_envs = 0.0


@configclass
class RobotStairsPrivilegedPlayEnvCfg(RobotPlayEnvCfg):
    observations: ObservationsWithPrivilegeCfg = ObservationsWithPrivilegeCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_ASCENDING_CFG
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 5
        self.scene.terrain.terrain_generator.curriculum = False
        self.observations.policy.history_length = 1
        self.observations.policy.enable_corruption = False
