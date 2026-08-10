"""All-terrain comprehensive config — 9 terrain types + height scanner in actor.

Warm-starts from climbing checkpoint (at_top=100% on slopes).
Actor sees policy(45) + height_scan(187) + base_lin_vel(3) = 235 dims.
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
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainGeneratorCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from .velocity_env_cfg import RobotEnvCfg, RobotPlayEnvCfg, ObservationsCfg
from unitree_rl_lab.tasks.locomotion import mdp

# ── All-terrain generator (9 types) ──────────────────────────────────
ALL_TERRAIN_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10, num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(0.02, 0.08), noise_step=0.01, border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.5), platform_width=2.0, border_width=0.25
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.1, step_height_range=(0.03, 0.20), step_width=0.3,
            platform_width=2.0, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.1, step_height_range=(0.03, 0.20), step_width=0.3,
            platform_width=2.0, border_width=1.0, holes=False,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.15, grid_width=0.45, grid_height_range=(0.025, 0.15), platform_width=2.0
        ),
        # Note: hf_wave and hf_stepping_stones cause segfaults in eval —
        # removed for stability, can re-add with separate debugging
    },
)


# ── Privileged actor observations ───────────────────────────────────
@configclass
class AllTerrainObsCfg(ObservationsCfg):
    @configclass
    class PrivilegedCfg(ObsGroup):
        height_scan = ObsTerm(func=mdp.height_scan,
                              params={"sensor_cfg": SceneEntityCfg("height_scanner")},
                              clip=(-1.0, 5.0))
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
    privileged: PrivilegedCfg = PrivilegedCfg()


# ── Distance reward ──────────────────────────────────────────────────
def distance_to_center(env, asset_cfg=SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    agent_pos = asset.data.root_pos_w[:, :2]
    goal_pos = env.scene.env_origins[:, :2]
    current_dist = torch.norm(agent_pos - goal_pos, dim=1)
    if not hasattr(env, "_prev_all_terrain"):
        env._prev_all_terrain = current_dist.clone()
        return torch.zeros_like(current_dist)
    reward = env._prev_all_terrain - current_dist
    env._prev_all_terrain = current_dist.clone()
    return reward


# ── Fixed spawn at terrain edge ─────────────────────────────────────
def reset_to_edge(env, env_ids, asset_cfg=SceneEntityCfg("robot")):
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


# ── Env config ──────────────────────────────────────────────────────
@configclass
class RobotAllTerrainEnvCfg(RobotEnvCfg):
    """All 9 terrain types + height scanner in actor. Warm-start from climbing."""

    observations: AllTerrainObsCfg = AllTerrainObsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = ALL_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 0

        self.observations.policy.history_length = 1
        self.episode_length_s = 30.0
        self.actions.JointPositionAction.scale = 0.25

        # Clear flat-ground rewards that fight climbing
        for key in ["joint_pos", "air_time_variance", "feet_slide", "energy", "joint_vel",
                     "flat_orientation_l2", "dof_pos_limits", "base_linear_velocity", "base_angular_velocity",
                     "feet_air_time"]:
            if hasattr(self.rewards, key):
                setattr(self.rewards, key, None)

        # Climbing-focused rewards
        self.rewards.track_lin_vel_xy = RewTerm(func=mdp.track_lin_vel_xy_exp, weight=2.0,
            params={"command_name": "base_velocity", "std": math.sqrt(0.25)})
        self.rewards.track_ang_vel_z = RewTerm(func=mdp.track_ang_vel_z_exp, weight=0.5,
            params={"command_name": "base_velocity", "std": math.sqrt(0.25)})
        self.rewards.joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
        self.rewards.joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1e-5)
        self.rewards.action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
        self.rewards.undesired_contacts = RewTerm(func=mdp.undesired_contacts, weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*thigh"), "threshold": 1.0})
        self.rewards.distance_improvement = RewTerm(func=distance_to_center, weight=1.0)

        # Fixed spawn
        self.events.reset_base = EventTerm(func=reset_to_edge, mode="reset")

        # Terminations
        if hasattr(self.terminations, "bad_orientation"):
            self.terminations.bad_orientation.params["limit_angle"] = 1.2

        # Heading toward centre
        cmd = self.commands.base_velocity
        cmd.heading_command = True
        cmd.rel_heading_envs = 1.0
        cmd.heading_control_stiffness = 2.0
        cmd.ranges.heading = (-math.pi, math.pi)
        cmd.rel_standing_envs = 0.0


@configclass
class RobotAllTerrainPlayEnvCfg(RobotPlayEnvCfg):
    observations: AllTerrainObsCfg = AllTerrainObsCfg()
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = ALL_TERRAIN_CFG
        self.scene.num_envs = 16
        self.scene.terrain.terrain_generator.curriculum = True
        self.scene.terrain.terrain_generator.num_rows = 6
        self.scene.terrain.terrain_generator.num_cols = 6
        self.scene.terrain.max_init_terrain_level = 5
        self.observations.policy.history_length = 1
        self.observations.policy.enable_corruption = False
