"""Stairs-focused terrain: higher stair proportion for faster climbing learning.

Warm-starts from the rough terrain checkpoint. Designed as a follow-up if the
standard rough mix does not produce stair climbing by 3000 iterations.
"""

import math

import torch
import isaaclab.terrains as terrain_gen
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from .velocity_env_cfg import RobotEnvCfg, RobotPlayEnvCfg
from .velocity_stairs_env_cfg import (
    _heading_commands,
    _isaaclab_rough_rewards,
    _robust_cmd_curriculum,
)

# Same as STAIRS_TERRAIN_CFG but stairs at 0.3 each (was 0.2) — 60% stairs total
STAIRS_FOCUSED_CFG = terrain_gen.TerrainGeneratorCfg(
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
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        # ONLY ascending stairs (no inverted) — force the policy to climb
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.4,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=0.5,  # tiny platform = less room to avoid stairs
            border_width=0.5,    # less flat border
            holes=False,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.1, grid_width=0.45, grid_height_range=(0.025, 0.1), platform_width=2.0
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
    },
)


@configclass
class RobotStairsFocusedEnvCfg(RobotEnvCfg):
    """Flat obs space + stairs-focused terrain. Warm-starts from rough checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_FOCUSED_CFG
        self.observations.policy.history_length = 1
        _isaaclab_rough_rewards(self)
        _heading_commands(self)
        _robust_cmd_curriculum(self)

        # Incentivise gaining height (dz > 0 = climbing stairs)
        self.rewards.track_height_up = RewTerm(
            func=_track_world_z_up,
            weight=2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )


def _track_world_z_up(env, asset_cfg):
    """Reward ONLY for increasing world Z (climbing). No penalty for descending."""
    robot = env.scene["robot"]
    cur_z = robot.data.root_pos_w[:, 2]
    prev_z = getattr(env, "_prev_root_z", cur_z.clone())
    env._prev_root_z = cur_z.clone()
    dz = cur_z - prev_z
    # Only reward positive dz, scale to make small climbs visible
    return torch.clamp(dz, min=0.0) * 20.0  # ~1.0 for 5cm climb, 0 for descent


@configclass
class RobotStairsFocusedPlayEnvCfg(RobotPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_FOCUSED_CFG
        self.observations.policy.history_length = 1
        _isaaclab_rough_rewards(self)
        _heading_commands(self)
        _robust_cmd_curriculum(self)
        self.rewards.track_height_up = RewTerm(
            func=_track_world_z_up,
            weight=2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
