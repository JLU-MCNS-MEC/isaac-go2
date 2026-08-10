"""Asymmetric teacher: actor is BLIND (matches flat checkpoint), critic sees height scan.

This allows warm-starting the actor from the proven flat/rough checkpoints, while
the critic learns to estimate values with privileged terrain information.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRndCfg,
)


@configclass
class AsymTeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Actor blind (45 dim), critic privileged (policy + height scan)."""

    experiment_name = "go2_stairs_teacher"
    max_iterations = 5000
    save_interval = 100
    # KEY: actor sees ONLY policy (45 dims → matches flat checkpoint → can warm-start)
    #       critic sees policy + privileged (247 dims → learns terrain value function)
    obs_groups = {"actor": ["policy"], "critic": ["policy", "privileged"]}

    num_steps_per_env = 24
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
        entropy_coef=0.01, num_learning_epochs=5, num_mini_batches=4,
        learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95,
        desired_kl=0.01, max_grad_norm=1.0,
    )
    rnd_cfg = RslRlRndCfg(
        weight=0.3,
        learning_rate=1e-3,
        predictor_hidden_dims=[256, 128],
        target_hidden_dims=[256, 128],
        state_normalization=True,
        reward_normalization=True,
    )
