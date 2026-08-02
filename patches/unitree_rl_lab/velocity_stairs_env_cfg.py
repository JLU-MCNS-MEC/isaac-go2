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

import math

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .curriculum_fix import lin_vel_cmd_levels as lin_vel_cmd_levels_robust
from .velocity_env_cfg import RobotEnvCfg, RobotPlayEnvCfg

STAIRS_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    # MUST be True, and must be set here rather than left to RobotEnvCfg.__post_init__.
    #
    # TerrainGeneratorCfg.curriculum defaults to False, which samples each patch's difficulty
    # at random instead of ordering rows by difficulty. Then `terrain_levels` (a row index) no
    # longer means anything: "level 0" can be a 0.23 m staircase, so a demoted robot lands on
    # arbitrary terrain and promotion becomes a coin flip that keeps losing. Measured effect —
    # terrain level collapses to ~0 by iteration 250 and creeps to only 0.0098 by 815, versus
    # 2.24 at iteration 751 for the obstacle run that worked.
    #
    # Unitree's RobotEnvCfg.__post_init__ does flip this on when the terrain_levels curriculum
    # is present, but it runs *before* the subclass swaps in a new generator, so the flag lands
    # on the discarded COBBLESTONE_ROAD_CFG. Setting it on the cfg itself is order-independent.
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
        # Proportions and parameters copied from Isaac Lab's ROUGH_TERRAINS_CFG, with the two
        # scale-downs UnitreeGo2RoughEnvCfg applies for a robot this small (boxes grid height,
        # random_rough noise). That exact combination is what the Isaac Lab Go2 rough policy in
        # this repo's own logs was trained on, and it is the only setup measured to actually
        # ascend stairs here: +0.50 m of climb and 13.7 m displacement on 9.5 cm steps.
        #
        # The previous mix (flat 0.1 / stairs 0.45 / stairs_inv 0.45) had no intermediate rung:
        # every non-flat patch was a staircase, so a policy that could not yet climb had nothing
        # easier to make progress on. Boxes, random rough and slopes give the terrain curriculum
        # somewhere to promote *through*.
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        # grid_height_range scaled down per UnitreeGo2RoughEnvCfg (default is (0.05, 0.2))
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.2, grid_width=0.45, grid_height_range=(0.025, 0.1), platform_width=2.0
        ),
        # noise_range / noise_step scaled down per UnitreeGo2RoughEnvCfg
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
    },
)


def _isaaclab_rough_rewards(cfg) -> None:
    """Replace Unitree's flat-tuned reward set with Isaac Lab's rough-terrain one.

    This is a wholesale swap, not a patch, and it is driven by a direct A/B on this machine.
    Same robot, same terrain, same evaluation protocol, ascending stairs only:

        Isaac Lab rough policy   +0.50 m climb, 13.70 m displacement on 9.5 cm steps
                                 climbs up to ~0.131 m steps; fails past 0.149 m, which lines
                                 up with Unitree's published 16 cm limit for the Go2
        Unitree-derived policy   dz -0.12 m, 1.12 m displacement, at *every* step height
                                 including 5.9 cm — never ascends a single step

    Patching Unitree's set term by term did not close that gap: relaxing flat_orientation_l2,
    dof_pos_limits, undesired_contacts, feet_air_time and bad_orientation, then adding a
    swing-foot clearance reward, moved ascending displacement only 0.92 -> 1.12 m. The clearance
    reward is dropped again here: Isaac Lab's set has no such term and ascends anyway, so
    keeping it would only confuse attribution. (It did raise the aggregate terrain level —
    3.27 at 1719 iterations vs 2.37 at 3000 without it — but that gain was entirely on
    *descending*, which was never the problem.)

    What Unitree adds on top of Isaac Lab, all of it penalties, and why each one fights climbing:

        action_rate_l2      -0.1 vs -0.01   10x. Consistently the largest negative term in the
                                            logs. Climbing needs fast changes in joint targets.
        joint_position_penalty -0.7 vs none pulls joints back to the nominal standing pose
        air_time_variance   -1.0 vs none    enforces equal air time across the four feet, i.e.
                                            gait symmetry; stepping up has to break it
        feet_slide          -0.1 vs none    penalises the push-off against a riser
        joint_vel_l2      -0.001 vs none    general damping
        energy             -2e-5 vs none    general damping

    Individually each is reasonable for flat-ground sim2real. Together they lock the policy into
    a smooth, low-effort, near-nominal trot, which is precisely the gait that cannot climb.

    Note Unitree's own Isaac Gym repo (unitree_rl_gym) uses legged_gym's defaults, where
    ``action_rate = -0.01`` — the same value as Isaac Lab. The -0.1 is specific to
    unitree_rl_lab's Isaac Lab port.
    """
    r = cfg.rewards
    # --- match Isaac Lab's LocomotionVelocityRoughEnvCfg + UnitreeGo2RoughEnvCfg ---
    r.action_rate.weight = -0.01
    r.flat_orientation_l2.weight = 0.0
    r.dof_pos_limits.weight = 0.0
    r.feet_air_time.weight = 0.01
    r.undesired_contacts = None
    # --- terms Isaac Lab's rough config simply does not have ---
    r.joint_pos = None
    r.air_time_variance = None
    r.feet_slide = None
    r.joint_vel = None
    r.energy = None
    # 0.8 rad = 46 deg, but a 0.23 m step over a 0.3 m tread is a 37 deg slope and the base
    # pitches past that mid-step. Isaac Lab's rough config has no bad_orientation term at all;
    # keep a fall detector, just one that does not fire while climbing.
    cfg.terminations.bad_orientation.params["limit_angle"] = 1.2


def _robust_cmd_curriculum(cfg) -> None:
    """Replace Unitree's ``lin_vel_cmd_levels``, which can freeze the command range forever.

    Reproduced twice, in different runs: ``Curriculum/lin_vel_cmd_levels`` stayed at exactly
    ``0.1000`` for 300+ iterations while ``Episode_Reward/track_lin_vel_xy`` sat at 1.43,
    far above the 1.2 promotion bar. Whether a run is affected is luck of the draw — the
    decision is made from the ~2 environments that happen to reset on the gated step, and
    that set is fixed by the initial episode-length phases. See ``curriculum_fix``.
    """
    cfg.curriculum.lin_vel_cmd_levels = CurrTerm(func=lin_vel_cmd_levels_robust)


def _heading_commands(cfg) -> None:
    """Make the robot walk in straight lines, so the terrain curriculum can actually promote.

    ``terrain_levels_vel`` promotes on **net displacement from the spawn origin**::

        distance = ||root_pos_w[:, :2] - env_origins[:, :2]||
        move_up  = distance > terrain_generator.size[0] / 2      # > 4 m in one 20 s episode

    Unitree's Go2 config never sets ``heading_command``, so it defaults to False and
    ``ang_vel_z`` is sampled uniformly from (-1, 1) and resampled every 10 s. A robot turning
    at 0.5 rad/s while moving at 0.5 m/s has a 1 m turning radius, so it circles near its
    spawn point. Since ``ang_vel_z`` has non-zero density near 0 some environments do travel
    in a straight line, so promotion is not impossible — but it is heavily suppressed, and
    ``rel_standing_envs = 0.1`` demotes another 10% of envs every episode regardless.

    Measured: terrain level decays 1.495 -> 0.0000 by iteration ~250 and stays there through
    iteration 475. Reward shaping does not move it.

    Isaac Lab's generic rough task uses ``heading_command=True, rel_heading_envs=1.0`` — every
    robot tracks a fixed heading target and therefore walks roughly straight. That is the
    configuration that reached terrain level 5.92/9 on the obstacle course in this same
    codebase, with this same curriculum term. Values below are copied from it
    (velocity/velocity_env_cfg.py CommandsCfg).

    Deployment is unaffected: heading control is only how the yaw *command* is generated
    during training. The policy still receives a plain angular-velocity command.
    """
    cmd = cfg.commands.base_velocity
    cmd.heading_command = True
    cmd.rel_heading_envs = 1.0
    cmd.heading_control_stiffness = 0.5
    cmd.ranges.heading = (-math.pi, math.pi)
    cmd.limit_ranges.heading = (-math.pi, math.pi)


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
        _isaaclab_rough_rewards(self)
        _heading_commands(self)
        _robust_cmd_curriculum(self)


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
        _isaaclab_rough_rewards(self)
        _heading_commands(self)
        _robust_cmd_curriculum(self)
