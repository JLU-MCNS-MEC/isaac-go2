"""Stairs variant of the official Unitree Go2 velocity task.

Derived from `velocity_env_cfg.RobotEnvCfg` with the smallest set of changes needed to make
stair climbing learnable. Everything else (rewards, actuators, events, PPO hyper-parameters)
is left exactly as Unitree ships it.

Changes vs. the shipped config, and why:
  1. Terrain: the shipped ``COBBLESTONE_ROAD_CFG`` has every sub-terrain except ``flat``
     commented out, so it can never produce stairs. Here ``pyramid_stairs`` /
     ``pyramid_stairs_inv`` are enabled using Unitree's own commented-out parameters verbatim
     (step_height_range=(0.05, 0.23), step_width=0.3, platform_width=3.0, border_width=1.0).
     A small ``flat`` share is kept so difficulty level 0 remains trivially passable.
  2. Policy observation history (``history_length = 5``): Unitree leaves this commented out in
     ``PolicyCfg.__post_init__``. The policy is blind (no height scan, no base linear velocity),
     so terrain shape has to be inferred from proprioception over time — history is the standard
     recipe for blind stair climbing and costs nothing at deployment.
  3. Critic height scan: enabled from Unitree's own commented-out block. This is privileged
     information for the value function only; the actor stays blind, so the policy remains
     deployable on the real robot unchanged.
"""

import isaaclab.terrains as terrain_gen
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .velocity_env_cfg import RobotEnvCfg, RobotPlayEnvCfg

STAIRS_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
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
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.45,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.45,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
    },
)


@configclass
class RobotStairsEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG
        # blind policy -> give it proprioceptive history so it can infer the steps
        self.observations.policy.history_length = 5
        # privileged height scan for the critic only (actor stays blind and deployable)
        self.observations.critic.height_scanner = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )


@configclass
class RobotStairsPlayEnvCfg(RobotPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG
        self.observations.policy.history_length = 5
        self.observations.critic.height_scanner = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )
