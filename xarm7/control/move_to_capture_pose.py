#!/usr/bin/env python3
# ==========================
# Retrieval_integration_SAM3.pyの起動シーケンス
# (init_pose -> waypoint再生 -> TCP Zオフセット)
# だけを単体で実行し、実際に撮影が行われる高さ・姿勢まで
# アームを移動させるための単体確認用コマンド。
#
# 使い方:
#   python -m xarm7.control.move_to_capture_pose <bookshelf_ID>
#   例: python -m xarm7.control.move_to_capture_pose 1-1-1-1
#
# bookshelf_ID の書式は master_*.json の bookshelf_ID と同じ
# "B-?-C-D"（B: 奇数=right/偶数=left, C: 昇降高さ・TCP Zオフセットのキー）。
# ==========================
import sys
sys.path.append("/home/catheter/pro_book/pro_hand_book_python")

import argparse
import math
import os
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
import yaml

from xarm7.control.xarm7 import XArm7
from xarm7.control.shelf_id_manager import ShelfIDManager


XARM_HOST = "192.168.2.221"  # DC controller

WAYPOINT_YAML = {
    "right": os.path.expanduser(
        "~/pro_book/pro_hand_book_python/ros2_ws/src/xarm7_teaching/"
        "config/init_to_capture_v2_integration_right.yaml"
    ),
    "left": os.path.expanduser(
        "~/pro_book/pro_hand_book_python/ros2_ws/src/xarm7_teaching/"
        "config/init_to_capture_v2_integration_left.yaml"
    ),
}

DEFAULT_SPEED = 1.0   # rad/s
DEFAULT_ACCEL = 1.0   # rad/s^2


def deg2rad_list(deg_list):
    return [math.radians(d) for d in deg_list]


def play_waypoints(arm: XArm7, node: Node, yaml_path: str):
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    waypoints = data["waypoints"]

    node.get_logger().info(
        f"Loaded {len(waypoints)} waypoints from:\n  {yaml_path}"
    )

    for wp in waypoints:
        name = wp.get("name", "?")
        q_rad = deg2rad_list(wp["q"])
        wait = wp.get("wait", True)
        sleep_t = wp.get("sleep", 0.0)

        node.get_logger().info(f"Move to {name}")

        ret = arm.arm.set_servo_angle(
            angle=q_rad,
            speed=DEFAULT_SPEED,
            mvacc=DEFAULT_ACCEL,
            is_radian=True,
            wait=wait,
        )

        if ret not in (0, 3):
            node.get_logger().error(
                f"Fatal motion error at {name}, code={ret}"
            )
            return False

        if sleep_t > 0.0:
            time.sleep(sleep_t)

    node.get_logger().info("Waypoint trajectory succeeded")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="撮影時の高さ・姿勢まで単体でアームを移動する"
    )
    parser.add_argument(
        "bookshelf_id",
        help='master_*.json と同じ bookshelf_ID (例: "1-1-1-1")',
    )
    args = parser.parse_args()

    rclpy.init()
    node = Node("move_to_capture_pose")

    try:
        node.get_logger().info("Connecting to xArm...")
        arm = XArm7(node=node, host=XARM_HOST)
        time.sleep(1.5)

        shelf_manager = ShelfIDManager(node)
        side, height, tcp_offset = shelf_manager.resolve_shelf_id(
            args.bookshelf_id
        )
        node.get_logger().info(
            f"[SHELF] id={args.bookshelf_id}, side={side}, "
            f"height={height:.1f} mm, tcp_offset={tcp_offset:.1f} mm"
        )

        # 上下機構を棚の高さへ
        target_pub = node.create_publisher(Float32, "/target_mm", 10)
        msg = Float32()
        msg.data = float(height)
        target_pub.publish(msg)
        node.get_logger().info(f"published /target_mm: {height}")

        # init姿勢へ
        node.get_logger().info("Move to init pose")
        arm.moveJ_to_init_Q_DEG()

        # 撮影姿勢(waypoint)へ
        yaml_path = WAYPOINT_YAML[side]
        node.get_logger().info(f"Playing YAML for side: {side}")
        if not play_waypoints(arm, node, yaml_path):
            node.get_logger().error("waypoint playback failed. abort.")
            return

        time.sleep(1.0)

        # 棚ごとのTCP Z微調整(実際の撮影高さへ)
        arm.moveL_tcp_z_offset(tcp_offset)

        node.get_logger().info(
            "撮影時の高さ・姿勢に到達しました。"
        )

    except KeyboardInterrupt:
        pass

    finally:
        try:
            arm.disconnect()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
