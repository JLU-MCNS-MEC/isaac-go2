import gymnasium as gym

gym.register(
    id="Unitree-Go2-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-Stairs",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_stairs_env_cfg:RobotStairsEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_stairs_env_cfg:RobotStairsPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# --- Go2 台阶 teacher->student 链路 (CTS arXiv:2405.10830 的两阶段基线) ---
gym.register(
    id="Unitree-Go2-Velocity-Stairs-TS",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_stairs_teacher_env_cfg:RobotStairsTeacherEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_stairs_teacher_env_cfg:RobotStairsTeacherPlayEnvCfg",
        # stage 1: privileged teacher (actor sees the height scan)
        "rsl_rl_cfg_entry_point": f"{__name__}.agents_stairs:StairsTeacherPPORunnerCfg",
        # stage 2: blind LSTM student distilled from that teacher
        "rsl_rl_distillation_cfg_entry_point": f"{__name__}.agents_stairs:StairsDistillationRunnerCfg",
    },
)

# --- Go2 高速平地：把指令上限从 ±1.0 提到 (-1.5, 3.0) ---
gym.register(
    id="Unitree-Go2-Velocity-Fast",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_fast_env_cfg:RobotFastEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_fast_env_cfg:RobotFastPlayEnvCfg",
        # same experiment_name as the base flat task so --resume can pick up its checkpoint
        "rsl_rl_cfg_entry_point": f"{__name__}.agents_fast:FastPPORunnerCfg",
    },
)
