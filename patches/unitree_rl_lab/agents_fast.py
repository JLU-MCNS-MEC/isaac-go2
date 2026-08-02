"""Agent config for the Go2 high-speed flat task.

``experiment_name`` deliberately matches the base flat task so that ``--resume`` finds the
already-trained 3000-iteration flat policy. Starting from it rather than from scratch is worth
roughly an hour: the gait is already good at 1 m/s, what is missing is the range above it.
"""

from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg


@configclass
class FastPPORunnerCfg(BasePPORunnerCfg):
    experiment_name = "unitree_go2_velocity"
    max_iterations = 3000
    save_interval = 100
