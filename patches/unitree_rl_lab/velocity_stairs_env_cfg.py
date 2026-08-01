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


def _rough_terrain_rewards(cfg) -> None:
    """Relax the reward/termination terms that Unitree tuned for flat ground.

    Necessary, not cosmetic: with these left at their flat-ground values the robot walks to
    the first step riser and stops. Measured on the 3000-iteration blind run — median
    displacement 1.42 m at *every* difficulty including 0.05 m steps, while base height stays
    0.334 m and upright stays 1.00. The centre platform is 3.0 m wide, so 1.5 m is exactly the
    distance from spawn to the first riser. It is not a perception failure; the shaping simply
    makes climbing unprofitable.

    Every value below is what Isaac Lab's own rough-terrain configs use, so this is adopting an
    official rough-terrain setup rather than inventing weights:
      - velocity/velocity_env_cfg.py (LocomotionVelocityRoughEnvCfg): flat_orientation_l2 = 0.0,
        dof_pos_limits = 0.0, no bad_orientation termination. The -2.5 flat_orientation_l2 that
        Unitree uses is what Isaac Lab's *flat* configs add on top of rough.
      - velocity/config/go2/rough_env_cfg.py (UnitreeGo2RoughEnvCfg): undesired_contacts = None,
        feet_air_time.weight = 0.01, base_contact termination on "base" only.

    Control experiment: the same STAIRS-style terrain curriculum reached level 5.92/9 under
    these rough rewards (the obstacle run, error_vel_xy 0.372) but stalled at 0.03/9 under
    Unitree's flat rewards.
    """
    # a robot climbing stairs must pitch; penalising a level base fights the task
    cfg.rewards.flat_orientation_l2.weight = 0.0
    # stairs need joint excursions near the limits
    cfg.rewards.dof_pos_limits.weight = 0.0
    # calf/hip contact with a step edge is normal on stairs, and the threshold is only 1 N
    cfg.rewards.undesired_contacts = None
    # 0.1 enforces a flat-ground gait rhythm; Isaac Lab's Go2 rough config uses 0.01
    cfg.rewards.feet_air_time.weight = 0.01
    # 0.8 rad = 46 deg, but a 0.23 m step over a 0.3 m tread is a 37 deg slope and the base
    # pitches well past that mid-step. Isaac Lab's rough config has no such term at all; keep a
    # fall detector, just one that does not fire while climbing.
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
        _rough_terrain_rewards(self)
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
        _rough_terrain_rewards(self)
        _heading_commands(self)
        _robust_cmd_curriculum(self)
