"""Agent configs for the Go2 stairs teacher→student pipeline.

Stage 1 (`StairsTeacherPPORunnerCfg`): ordinary PPO, but the actor sees the height scan.
Stage 2 (`StairsDistillationRunnerCfg`): the trained teacher supervises a blind LSTM student.

The teacher model definition in stage 2 must match the architecture trained in stage 1,
otherwise the checkpoint will not load.
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlRNNModelCfg,
)

from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg

# hidden sizes shared by the teacher in both stages — keep in sync or the load fails
TEACHER_HIDDEN_DIMS = [512, 256, 128]


@configclass
class StairsTeacherPPORunnerCfg(BasePPORunnerCfg):
    """Stage 1 — privileged teacher: the actor gets the terrain height scan."""

    experiment_name = "go2_stairs_teacher"
    max_iterations = 3000
    save_interval = 100
    obs_groups = {"actor": ["policy", "privileged"], "critic": ["policy", "privileged"]}


@configclass
class StairsDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """Stage 2 — blind LSTM student distilled from the privileged teacher."""

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    # deliberately the *teacher's* experiment name. train.py resolves the checkpoint to load
    # from logs/rsl_rl/<experiment_name>, so this is how the trained teacher gets found —
    # the same convention Isaac Lab's ANYmal-D distillation configs use. Distillation runs
    # land in the same folder under their own timestamp; pass --run_name distill to label them.
    experiment_name = "go2_stairs_teacher"
    # student sees only what the real robot has; teacher keeps the height scan
    obs_groups = {"student": ["policy"], "teacher": ["policy", "privileged"]}
    student = RslRlRNNModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=TEACHER_HIDDEN_DIMS,
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=15,
    )
