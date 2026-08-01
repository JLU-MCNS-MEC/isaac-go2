"""Teacher/student variant of the Go2 stairs task.

Same stairs terrain as `RobotStairsEnvCfg`, plus one extra observation group `height`
carrying the terrain height scan. One environment serves both stages, because rsl-rl's
`obs_groups` decides who sees what:

    teacher PPO   obs_groups = {"actor":   ["policy", "height"], "critic": ["policy", "height"]}
    distillation  obs_groups = {"student": ["policy"],           "teacher": ["policy", "height"]}

So the teacher learns *with* the height map, and the student is distilled down to the blind
proprioceptive observation that the real robot actually has.

Motivated by CTS (arXiv:2405.10830), which trains a privileged teacher and a blind student.
CTS trains both concurrently; no code was released, so this uses the conventional two-stage
teacher→student distillation that CTS benchmarks against (CTS reports ~20% lower velocity
tracking error than this baseline).

The blind policy group here has **no frame stacking** — memory is the student LSTM's job.
`RobotStairsEnvCfg` sets `history_length = 5`; that is undone below.
"""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .curriculum_fix import lin_vel_cmd_levels as lin_vel_cmd_levels_robust
from .velocity_env_cfg import ObservationsCfg
from .velocity_stairs_env_cfg import STAIRS_TERRAIN_CFG, RobotStairsEnvCfg, RobotStairsPlayEnvCfg


@configclass
class ObservationsWithHeightCfg(ObservationsCfg):
    """Adds a privileged `height` group on top of the shipped policy/critic groups."""

    @configclass
    class HeightCfg(ObsGroup):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    height: HeightCfg = HeightCfg()


@configclass
class RobotStairsTeacherEnvCfg(RobotStairsEnvCfg):
    observations: ObservationsWithHeightCfg = ObservationsWithHeightCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG
        # the student LSTM carries the memory; drop the hand-rolled history
        self.observations.policy.history_length = 0
        # shipped version can freeze the command range at ±0.1 m/s forever — see curriculum_fix
        self.curriculum.lin_vel_cmd_levels = CurrTerm(func=lin_vel_cmd_levels_robust)


@configclass
class RobotStairsTeacherPlayEnvCfg(RobotStairsPlayEnvCfg):
    observations: ObservationsWithHeightCfg = ObservationsWithHeightCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG
        self.observations.policy.history_length = 0
        self.curriculum.lin_vel_cmd_levels = CurrTerm(func=lin_vel_cmd_levels_robust)
