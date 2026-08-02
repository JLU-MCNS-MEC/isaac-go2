"""High-speed flat variant of the Unitree Go2 velocity task.

Unitree caps the shipped task at +/-1.0 m/s. The hardware is rated 2.5 m/s (Go2 Air), 3.5 m/s
(Pro) and 5 m/s (EDU), so that cap is a training choice, not a machine limit.

Measured on the 3000-iteration flat policy with a velocity step sweep, the ceiling and the
reason for it:

    cmd   vx     ratio  peak joint speed        peak torque       base height
    1.0   0.955   96%   4.21 rad/s  (31%)      10.40 N.m (51%)      0.340
    1.5   1.401   93%   5.93 rad/s  (44%)      12.40 N.m (61%)      0.343
    2.0   1.700   85%   7.67 rad/s  (57%)      15.20 N.m (75%)      0.340
    2.5   0.571   23%   7.41 rad/s  (55%)      18.39 N.m (91%)      0.300
    3.0   0.062    2%   6.19 rad/s  (46%)      16.63 N.m (82%)      0.230

Percentages are against the Go2HV actuator's 13.5 rad/s knee point (full torque) and 20.2 N.m
peak. At the 1.70 m/s ceiling the motors still have 43% speed headroom and 25% torque headroom,
so the ceiling is not actuation. Past 2.5 m/s the policy does not saturate gracefully, it
collapses — speed falls to 0.06 m/s and the base sinks to 0.23 m while torque climbs to 91%.
That is out-of-distribution behaviour: the policy has never been asked for such a command.

Changes vs. the shipped flat task:
  1. limit_ranges.lin_vel_x -> (-1.5, 3.0). Asymmetric on purpose; there is no reason to chase
     3 m/s backwards. The command curriculum still ramps up from +/-0.1, so the policy is not
     thrown at 3 m/s on iteration 0.
  2. action_rate -0.1 -> -0.02. Peak joint speed has to roughly double to reach 3 m/s, which
     means a higher stride frequency, which means faster changes in joint targets. -0.1 is
     already the largest negative term in the log and is 10x what Isaac Lab and legged_gym use.
  3. Longer episode (20 s -> 30 s), so a run at 3 m/s is not dominated by the acceleration
     phase when the reward is averaged, and so each episode contains more push events.
  4. Push disturbance doubled (+/-0.5 -> +/-1.0 m/s). A 600 s endurance run showed only 2.3 %
     of robots stay up for 10 minutes, median fall at 47 s; the per-push failure rate is about
     4.6 %, which a 20 s episode cannot surface. Details in ``_fast_setup``.
"""

from isaaclab.utils import configclass

from .curriculum_fix import lin_vel_cmd_levels as lin_vel_cmd_levels_robust
from .velocity_env_cfg import RobotEnvCfg, RobotPlayEnvCfg

from isaaclab.managers import CurriculumTermCfg as CurrTerm


def _fast_setup(cfg) -> None:
    lim = cfg.commands.base_velocity.limit_ranges
    lim.lin_vel_x = (-1.5, 3.0)
    lim.lin_vel_y = (-0.6, 0.6)

    # a higher stride frequency needs faster action changes; -0.1 fights that hard
    cfg.rewards.action_rate.weight = -0.02

    # the shipped command curriculum can freeze at its initial +/-0.1 forever — see curriculum_fix
    cfg.curriculum.lin_vel_cmd_levels = CurrTerm(func=lin_vel_cmd_levels_robust)

    # 3 m/s for 20 s is 60 m; give the steady-state phase more weight in the episode average.
    # Longer episodes also matter for robustness — see below.
    cfg.episode_length_s = 30.0

    # --- push robustness -----------------------------------------------------------------
    # A 600 s endurance run of the 1.0 m/s policy (256 envs, observation noise on, the shipped
    # push event active) exposed a failure the 20 s evaluations could not see:
    #
    #     completed the full 600 s      6 / 256  = 2.3 %
    #     median distance before a fall 35.9 m  (47 s)
    #     earliest fall                 24.5 m  (31 s)
    #
    # Nothing falls before 31 s, so every earlier 20 s test honestly reported 100 % survival —
    # the test simply never reached the failure regime. Back out the per-push failure rate:
    # ~80 pushes in 600 s and 2.3 % survival gives (1-p)^80 = 0.023, so p is about 4.6 %. Small
    # enough to be invisible across the 2-4 pushes of a 20 s training episode, and fatal once
    # they compound.
    #
    # The fix is to make a training episode look more like the long run: bigger shoves, and
    # more of them per episode (30 s at 5-10 s spacing is ~5 pushes vs ~3 before).
    cfg.events.push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}


@configclass
class RobotFastEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _fast_setup(self)


@configclass
class RobotFastPlayEnvCfg(RobotPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _fast_setup(self)
