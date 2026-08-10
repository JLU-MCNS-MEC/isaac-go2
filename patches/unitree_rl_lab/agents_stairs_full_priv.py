"""Fully privileged stairs agent: BOTH actor and critic see height scan.

Actor: policy(45) + height_scan(187) + base_lin_vel(3) ≈ 235 dims
Critic: same as actor ≈ 235 dims

Warm-starts from best privileged-critic checkpoint (model_5200).
Actor's height-scan weights are randomly initialized.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class StairsFullPrivPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    experiment_name = "go2_stairs_privileged"
    load_run = "warm_full_priv"
    load_checkpoint = "model_full_priv.pt"
    resume = True
    max_iterations = 5000
    save_interval = 100
    # BOTH actor and critic see privileged info
    obs_groups = {"actor": ["policy", "privileged"], "critic": ["policy", "privileged"]}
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
