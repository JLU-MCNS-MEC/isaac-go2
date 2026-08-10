"""Rough terrain config matching the flat policy's observation space for warm-start.

The full stairs config (history_length=5, critic height scan) changes the observation
dimensions so a flat checkpoint cannot be loaded. This config keeps the flat observation
space exactly and only changes terrain + rewards + commands.
"""

import math

from isaaclab.utils import configclass

from .velocity_env_cfg import RobotEnvCfg, RobotPlayEnvCfg
from .velocity_stairs_env_cfg import (
    STAIRS_TERRAIN_CFG,
    _heading_commands,
    _isaaclab_rough_rewards,
    _robust_cmd_curriculum,
)


@configclass
class RobotRoughWarmEnvCfg(RobotEnvCfg):
    """Flat obs space + rough terrain + rough rewards.  Warm-starts from flat checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        # Swap in the rough terrain (stairs + boxes + slopes + rough + flat)
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG
        # Keep flat observation space (NO history_length, NO critic height scan)
        # so the flat checkpoint loads without dimension mismatch.
        self.observations.policy.history_length = 1  # default, explicit
        # Replace rewards and commands with rough-terrain versions
        _isaaclab_rough_rewards(self)
        _heading_commands(self)
        _robust_cmd_curriculum(self)


@configclass
class RobotRoughWarmPlayEnvCfg(RobotPlayEnvCfg):
    """Play config matching the warm-start rough training."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG
        self.observations.policy.history_length = 1
        _isaaclab_rough_rewards(self)
        _heading_commands(self)
        _robust_cmd_curriculum(self)
