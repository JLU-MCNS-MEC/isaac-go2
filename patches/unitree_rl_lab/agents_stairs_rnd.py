"""Agent config with RND curiosity bonus for stair climbing exploration.

Warm-starts from the stairs-adapted checkpoint (model_5600, terrain 5+).
RND provides intrinsic reward for visiting novel states → encourages trying to climb.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRndCfg,
)


@configclass
class StairsRNDPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    experiment_name = "unitree_go2_velocity_stairs_focused"
    load_run = "warm_5600_dz2"
    load_checkpoint = "model_5600.pt"
    resume = True

    num_steps_per_env = 24
    max_iterations = 5000           # 5000 more iterations = ~6h total stair training
    save_interval = 100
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
    # RND: reward policy for visiting novel states (encourages exploring climbing)
    rnd_cfg = RslRlRndCfg(
        weight=0.3,                    # intrinsic reward weight
        learning_rate=1e-3,
        predictor_hidden_dims=[256, 128],
        target_hidden_dims=[256, 128],
        state_normalization=True,
        reward_normalization=True,
    )
