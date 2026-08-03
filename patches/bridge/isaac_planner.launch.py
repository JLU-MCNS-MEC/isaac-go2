"""Launch SCAN-Planner against Isaac Lab instead of its own simulator.

SCAN-Planner's shipped ``run.launch.py`` starts eight nodes; three of them are its simulator
(``mockamap`` for the map, ``pcl_render_node`` for the fake LiDAR, ``go2_kinematic_sim`` for a
point-mass integrator). Isaac Lab replaces exactly those three, so this launch keeps only:

    scan_planner_node        the planner + FSM
    closed_loop_controller   turns the planned B-spline into cmd_vel

and leaves the sensing/dynamics to Isaac Lab over the ZeroMQ bridge:

    isaac_side.py (env_isaaclab)  <--ZMQ-->  ros_side.py (ros_humble)  <--ROS 2-->  this launch

Parameter values follow ``run.launch.py``'s non-real branch, notably
``grid_map.cloud_is_world = True`` — the bridge publishes the scan already in world frame.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    share = get_package_share_directory("scan_planner")
    planner_yaml = os.path.join(share, "config", "planner.yaml")
    controllers_yaml = os.path.join(share, "config", "controllers.yaml")

    navi_mode = int(LaunchConfiguration("navi_mode").perform(context))
    common = {"use_sim_time": False}
    overrides = {
        **common,
        "fsm.navi_mode": navi_mode,
        "grid_map.sensor_type": "lidar",
        # the bridge already transforms the scan into world coordinates
        "grid_map.cloud_is_world": True,
        "grid_map.need_extrinsic": False,
        "map_size_x": float(LaunchConfiguration("map_size_x").perform(context)),
        "map_size_y": float(LaunchConfiguration("map_size_y").perform(context)),
        "map_size_z": float(LaunchConfiguration("map_size_z").perform(context)),
    }

    return [
        Node(
            package="scan_planner",
            executable="scan_planner_node",
            name="scan_planner_node",
            output="screen",
            parameters=[planner_yaml, overrides],
            remappings=[
                ("body_pose", "/quad_0/body_pose"),
                ("sensor_pose", "/quad_0/lidar_pose"),
                ("cloud", "/quad_0/cloud"),
                ("depth", "/quad_0/depth"),
                ("move_base_simple/goal", "/move_base_simple/goal"),
                ("initial_path", "/initial_path"),
            ],
        ),
        Node(
            package="scan_planner",
            executable="closed_loop_controller",
            name="closed_loop_controller",
            output="screen",
            # Retuned for a real robot. The shipped gains (kp_yaw 1.5, time_forward 0.8) were
            # tuned against go2_kinematic_sim, an ideal integrator that applies cmd_vel with no
            # lag. The desired yaw is the trajectory tangent time_forward seconds ahead, so a
            # robot turning at w sees a standing error of roughly time_forward * w, and the loop
            # closes at kp_yaw * time_forward. At 1.5 * 0.8 = 1.2 > 1 that is unstable: driving
            # the RL-controlled Go2 (which has ~0.3 s of tracking lag) it saturated at
            # max_vyaw = 1.0 with vy pinned at max_vy = 0.35 and drove a 0.6 m circle for 75 s
            # while the planner replanned 70 times, all of them correct.
            parameters=[controllers_yaml, common, {
                "kp_yaw": float(LaunchConfiguration("kp_yaw").perform(context)),
                "time_forward": float(LaunchConfiguration("time_forward").perform(context)),
            }],
            remappings=[
                ("body_pose", "/quad_0/body_pose"),
                ("cmd_vel", "/quad_0/cmd_vel"),
            ],
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("navi_mode", default_value="1"),
        # kp_yaw * time_forward must stay below 1 for the yaw loop to converge
        DeclareLaunchArgument("kp_yaw", default_value="0.8"),
        DeclareLaunchArgument("time_forward", default_value="0.4"),
        DeclareLaunchArgument("map_size_x", default_value="60.0"),
        DeclareLaunchArgument("map_size_y", default_value="60.0"),
        DeclareLaunchArgument("map_size_z", default_value="5.0"),
        OpaqueFunction(function=_setup),
    ])
