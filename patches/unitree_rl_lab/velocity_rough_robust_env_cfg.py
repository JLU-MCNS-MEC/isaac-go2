"""Rough terrain + aggressive domain randomisation for robustness benchmarks.

Extends the stairs config with amplified domain randomisation targeting:

  Test 1.7  Payload 8 kg     → base mass up to +10 kg (was +3)
  Test 5.2  Push ±1.0 m/s    → stronger, more frequent pushes
  Test 5.5  Low friction     → wider friction range
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .velocity_stairs_env_cfg import (
    RobotStairsEnvCfg,
    RobotStairsPlayEnvCfg,
)


@configclass
class RobotRoughRobustEnvCfg(RobotStairsEnvCfg):
    """Stairs config with amplified domain randomisation."""

    def __post_init__(self):
        super().__post_init__()

        # --- mass: +10 kg payload range (was -1.0 to +3.0 in base) ---
        self.events.add_base_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "mass_distribution_params": (-1.0, 10.0),
                "operation": "add",
                "distribution": "uniform",
            },
        )

        # --- push: up to ±1.0 m/s, every 3-8 s (was ±0.5, every 5-10s) ---
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(3.0, 8.0),
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
            },
        )

        # --- friction: wider range for low-friction robustness ---
        self.events.physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.2, 1.5),
                "dynamic_friction_range": (0.2, 1.2),
                "restitution_range": (0.0, 0.5),
                "num_buckets": 64,
            },
        )


@configclass
class RobotRoughRobustPlayEnvCfg(RobotStairsPlayEnvCfg):
    """Play config matching the robust training setup."""

    def __post_init__(self):
        super().__post_init__()
