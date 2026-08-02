#!/usr/bin/env python3
"""ROS 2 half of the SCAN-Planner bridge. Run this in the ``ros_humble`` conda env.

Converts between ZeroMQ frames from the Isaac Lab process and the topics SCAN-Planner expects.
It stands in for ``go2_kinematic_sim`` plus ``pcl_render_node`` from SCAN-Planner's own
simulator, so the planner cannot tell it is now driving an articulated robot under an RL
controller instead of a kinematic point mass.

    ZMQ SUB 5555 (from Isaac Lab)          ROS 2 publications
        pose + twist                  ->   /quad_0/body_pose    nav_msgs/Odometry
        pose + twist                  ->   /quad_0/lidar_pose   nav_msgs/Odometry
        point cloud (world frame)     ->   /quad_0/cloud        sensor_msgs/PointCloud2

    ROS 2 subscription                     ZMQ PUB 5556 (to Isaac Lab)
        /quad_0/cmd_vel  Twist        ->   float32[3] = vx, vy, wz

The cloud is published in the world frame because ``run.launch.py`` sets
``grid_map.cloud_is_world = True`` on the non-real path.
"""

import argparse
import struct
import threading

import numpy as np
import rclpy
import zmq
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField


def sensor_qos(depth: int = 5) -> QoSProfile:
    """RELIABLE on purpose, even though a real sensor driver would use BEST_EFFORT.

    SCAN-Planner subscribes with rclcpp's default QoS, which is RELIABLE. In ROS 2 a
    BEST_EFFORT publisher does not match a RELIABLE subscriber at all: the topic shows healthy
    publish rates, `ros2 topic hz` reports data, and the subscriber still receives nothing.
    That is exactly how it failed the first time — /quad_0/body_pose ran at 108 Hz while the
    planner FSM sat in INIT waiting for its first odometry message.
    """
    return QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=depth,
        durability=QoSDurabilityPolicy.VOLATILE,
    )


class IsaacBridge(Node):
    def __init__(self, pub_port: int, sub_port: int, frame: str):
        super().__init__("isaac_scan_bridge")
        self.frame = frame

        self.pub_odom = self.create_publisher(Odometry, "/quad_0/body_pose", sensor_qos(10))
        self.pub_lidar_pose = self.create_publisher(Odometry, "/quad_0/lidar_pose", sensor_qos(10))
        self.pub_cloud = self.create_publisher(PointCloud2, "/quad_0/cloud", sensor_qos(5))
        self.create_subscription(Twist, "/quad_0/cmd_vel", self.on_cmd, 10)

        ctx = zmq.Context()
        self.zsub = ctx.socket(zmq.SUB)
        self.zsub.connect(f"tcp://127.0.0.1:{pub_port}")
        self.zsub.setsockopt_string(zmq.SUBSCRIBE, "")
        self.zsub.setsockopt(zmq.CONFLATE, 0)  # keep every frame; clouds are the useful ones
        self.zpub = ctx.socket(zmq.PUB)
        self.zpub.bind(f"tcp://127.0.0.1:{sub_port}")

        self.n_state = 0
        self.n_cloud = 0
        self.n_cmd = 0
        self.create_timer(5.0, self.report)

        threading.Thread(target=self.rx_loop, daemon=True).start()
        self.get_logger().info(
            f"bridge up: ZMQ SUB {pub_port} -> /quad_0/{{body_pose,lidar_pose,cloud}}, "
            f"/quad_0/cmd_vel -> ZMQ PUB {sub_port}"
        )

    # ---- planner -> Isaac Lab -----------------------------------------------------------
    def on_cmd(self, msg: Twist):
        self.zpub.send(
            np.array([msg.linear.x, msg.linear.y, msg.angular.z], dtype=np.float32).tobytes()
        )
        self.n_cmd += 1

    # ---- Isaac Lab -> planner -----------------------------------------------------------
    def rx_loop(self):
        while rclpy.ok():
            try:
                parts = self.zsub.recv_multipart()
            except zmq.ZMQError:
                break
            if len(parts) != 3:
                continue
            header = np.frombuffer(parts[0], dtype=np.float64)
            state = np.frombuffer(parts[1], dtype=np.float32)
            n_pts, has_cloud = int(header[1]), header[2] > 0.5

            now = self.get_clock().now().to_msg()
            pos, quat, lin, ang = state[0:3], state[3:7], state[7:10], state[10:13]

            odom = Odometry()
            odom.header.stamp = now
            odom.header.frame_id = self.frame
            odom.child_frame_id = "base"
            odom.pose.pose.position.x = float(pos[0])
            odom.pose.pose.position.y = float(pos[1])
            odom.pose.pose.position.z = float(pos[2])
            # Isaac Lab quaternions are wxyz; ROS is xyzw
            odom.pose.pose.orientation.w = float(quat[0])
            odom.pose.pose.orientation.x = float(quat[1])
            odom.pose.pose.orientation.y = float(quat[2])
            odom.pose.pose.orientation.z = float(quat[3])
            odom.twist.twist.linear.x = float(lin[0])
            odom.twist.twist.linear.y = float(lin[1])
            odom.twist.twist.linear.z = float(lin[2])
            odom.twist.twist.angular.x = float(ang[0])
            odom.twist.twist.angular.y = float(ang[1])
            odom.twist.twist.angular.z = float(ang[2])
            self.pub_odom.publish(odom)
            # the LiDAR rides on the base; a fixed offset would go here if it mattered
            self.pub_lidar_pose.publish(odom)
            self.n_state += 1

            if has_cloud and n_pts > 0:
                pts = np.frombuffer(parts[2], dtype=np.float32).reshape(-1, 3)
                self.pub_cloud.publish(self.make_cloud(pts, now))
                self.n_cloud += 1

    def make_cloud(self, pts: np.ndarray, stamp) -> PointCloud2:
        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame
        msg.height = 1
        msg.width = pts.shape[0]
        msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * pts.shape[0]
        msg.is_dense = True
        msg.data = pts.astype(np.float32).tobytes()
        return msg

    def report(self):
        self.get_logger().info(
            f"state={self.n_state}  clouds={self.n_cloud}  cmd_vel_in={self.n_cmd}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pub_port", type=int, default=5555, help="ZMQ port Isaac Lab publishes on")
    ap.add_argument("--sub_port", type=int, default=5556, help="ZMQ port Isaac Lab listens on")
    ap.add_argument("--frame", type=str, default="world")
    args = ap.parse_args()

    rclpy.init()
    node = IsaacBridge(args.pub_port, args.sub_port, args.frame)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
