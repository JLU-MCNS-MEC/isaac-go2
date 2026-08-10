"""Stairs-focused + privileged critic for asymmetric teacher.

Actor: policy only (45 dims, history_length=1 → matches rough checkpoints)
Critic: policy + height scan + base velocity (privileged terrain info)
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .velocity_stairs_focused_env_cfg import (
    STAIRS_FOCUSED_CFG,
    RobotStairsFocusedEnvCfg,
    RobotStairsFocusedPlayEnvCfg,
    _heading_commands,
    _isaaclab_rough_rewards,
    _robust_cmd_curriculum,
    _track_world_z_up,
)
from .velocity_env_cfg import ObservationsCfg


@configclass
class ObservationsWithPrivilegedCfg(ObservationsCfg):
    """Adds privileged group for critic only."""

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


@configclass
class RobotStairsFocusedTeacherEnvCfg(RobotStairsFocusedEnvCfg):
    """Stairs-focused config + privileged critic.  Actor stays at 45 dims."""

    observations: ObservationsWithPrivilegedCfg = ObservationsWithPrivilegedCfg()

    def __post_init__(self):
        super().__post_init__()
        # Ensure history_length=1 for warm-start compatibility
        self.observations.policy.history_length = 1


@configclass
class RobotStairsFocusedTeacherPlayEnvCfg(RobotStairsFocusedPlayEnvCfg):
    """Play config with privileged critic."""

    observations: ObservationsWithPrivilegedCfg = ObservationsWithPrivilegedCfg()

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 1
