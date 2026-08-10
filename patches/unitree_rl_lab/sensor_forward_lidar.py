"""Forward-facing LiDAR sensor for Go2 room perception.

Add to any env config's __post_init__ to enable forward obstacle detection.
The sensor is independent of policy training — used by perception/navigation modules
at inference time to generate velocity commands for the blind locomotion policy.

Architecture:
  height_scanner (↓ 187 rays) ──→ terrain height → gait adjustment
  forward_lidar   (→ 1281 rays) ──→ obstacle detection → path planning
                                        ↓
                              velocity commands → blind policy → joint actions

Usage — add to env_cfg.__post_init__():
    from isaaclab.sensors import RayCasterCfg, patterns

    self.scene.forward_lidar = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        update_period=0.02,
        offset=RayCasterCfg.OffsetCfg(pos=(0.3, 0.0, 0.15)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(
            resolution=0.05, size=[3.0, 1.0], direction=(1.0, 0.0, 0.0)
        ),
        max_distance=5.0,
        mesh_prim_paths=["/World/ground"],
    )

Sensor specs:
  - Position: 0.3m forward, 0.15m height from robot base
  - Direction: forward (1, 0, 0), yaw-attached to robot
  - Grid: 3.0m × 1.0m at 0.05m resolution → 1281 rays
  - Max range: 5.0m
  - Update: every 0.02s (50Hz)

Verified: registers 1281 rays in training (see train_lidar.log).
"""

from isaaclab.sensors import RayCasterCfg, patterns

FORWARD_LIDAR_CFG = RayCasterCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",
    update_period=0.02,
    offset=RayCasterCfg.OffsetCfg(pos=(0.3, 0.0, 0.15)),
    ray_alignment="yaw",
    pattern_cfg=patterns.GridPatternCfg(
        resolution=0.05,
        size=[3.0, 1.0],
        direction=(1.0, 0.0, 0.0),
    ),
    max_distance=5.0,
    mesh_prim_paths=["/World/ground"],
)
