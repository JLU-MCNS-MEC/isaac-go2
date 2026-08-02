"""Teacher/student variant of the Go2 stairs task.

Same stairs terrain as `RobotStairsEnvCfg`, plus one extra `privileged` observation group
carrying the terrain height scan and the true base linear velocity. One environment serves both
stages, because rsl-rl's `obs_groups` decides who sees what:

    teacher PPO   obs_groups = {"actor": ["policy","privileged"], "critic": ["policy","privileged"]}
    distillation  obs_groups = {"student": ["policy"],          "teacher": ["policy","privileged"]}

So the teacher learns *with* the terrain map and true velocity, and the student is distilled
down to the blind proprioceptive observation that the real robot actually has.

Motivated by CTS (arXiv:2405.10830), which trains a privileged teacher and a blind student.
CTS trains both concurrently; no code was released, so this uses the conventional two-stage
teacher→student distillation that CTS benchmarks against (CTS reports ~20% lower velocity
tracking error than this baseline).

The proprioceptive history from `RobotStairsEnvCfg` (`history_length = 5`) is kept, so the
teacher's input is a strict superset of the student's. See `RobotStairsTeacherEnvCfg`.
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .velocity_env_cfg import ObservationsCfg
from .velocity_stairs_env_cfg import STAIRS_TERRAIN_CFG, RobotStairsEnvCfg, RobotStairsPlayEnvCfg


@configclass
class ObservationsWithHeightCfg(ObservationsCfg):
    """Adds a `privileged` group: terrain height scan plus the true base linear velocity.

    ``base_lin_vel`` matters more than it looks. Unitree's Go2 policy group deliberately omits
    it (it is not measurable on the real robot), so a *single-frame* policy observation cannot
    estimate forward speed at all — which is exactly what the velocity-tracking reward scores.
    The teacher runs plain PPO over an MLP and has no recurrence to recover it from, so it goes
    in the privileged group, where it costs nothing: the student never sees this group.
    """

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
class RobotStairsTeacherEnvCfg(RobotStairsEnvCfg):
    """Teacher env: everything the blind baseline sees, plus the privileged group.

    Do NOT zero ``history_length`` here. An earlier version did, on the reasoning that the
    student's LSTM would carry the memory — but that reasoning applies to the student, not the
    teacher. It left the teacher on 45 single-frame dims + 187 height = 232, while the blind
    baseline had 225 (45 x 5 frames), so the teacher was *trading away* temporal history rather
    than gaining privileged information. Measured result: the teacher tracked worse than the
    blind baseline it is supposed to teach (error_vel_xy 0.486 vs 0.438 at ~1100 iterations),
    and a handicapped teacher cannot supervise anything.

    Keeping the inherited history makes the teacher's input a strict superset of the student's:
    225 (shared proprioceptive history) + 190 (privileged) = 415.
    """

    observations: ObservationsWithHeightCfg = ObservationsWithHeightCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG


@configclass
class RobotStairsTeacherPlayEnvCfg(RobotStairsPlayEnvCfg):
    observations: ObservationsWithHeightCfg = ObservationsWithHeightCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG
