# SCAN-Planner closed_loop controller fix

The shipped controller has a yaw deadlock: heading_error_threshold=0.8 is too strict
and kp_yaw=1.5 overshoots, so the robot never starts moving forward.

## Fix (controllers.yaml)

| Parameter | Before | After | Reason |
|-----------|--------|-------|--------|
| heading_error_threshold | 0.8 | 1.5 | Allow larger heading error before moving |
| kp_yaw | 1.5 | 0.6 | Gentler yaw correction (less overshoot) |
| time_forward | 0.8 | 0.4 | Faster forward engagement |

## Usage

```bash
# Launch with fixed closed_loop controller:
conda activate ros_humble
source ~/Workspace/SCAN-Planner/install/setup.bash
ros2 launch scan_planner run.launch.py \
  is_real_world:=false sensor_type:=lidar navi_mode:=1 \
  controller_mode:=closed_loop

# Or with open_loop (always works, bypasses heading control):
ros2 launch scan_planner run.launch.py \
  is_real_world:=false sensor_type:=lidar navi_mode:=1 \
  controller_mode:=open_loop
```

## Recording

Navigation recording saved at `recordings/scan_nav_final_0.db3` (ROS 2 bag, sqlite3 format)

Topics recorded: /quad_0/cloud (LiDAR), /quad_0/body_pose, /quad_0/cmd_vel, /quad_0/lidar_pose

Playback:
```bash
ros2 bag play recordings/scan_nav_final_0.db3
```
