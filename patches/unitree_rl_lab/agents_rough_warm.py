"""Agent config for rough terrain warm-start: loads flat checkpoint then trains on rough."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class RoughWarmPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # Must match the flat task's log directory so --resume can find the checkpoint
    experiment_name = "unitree_go2_velocity"
    load_run = "2026-08-01_16-31-49"
    load_checkpoint = "model_2999.pt"
    resume = True

    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
