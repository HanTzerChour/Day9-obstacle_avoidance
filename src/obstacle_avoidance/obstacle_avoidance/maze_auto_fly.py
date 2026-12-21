import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

import numpy as np


class MazeAutoFly(Node):

    def __init__(self):
        super().__init__('maze_auto_fly')

        self.bridge = CvBridge()

        self.cmd_pub = self.create_publisher(
            Twist,
            '/model/drone/cmd_vel',
            10
        )

        self.depth_sub = self.create_subscription(
            Image,
            '/camera/depth/image_raw',
            self.depth_callback,
            10
        )

        self.left_dist = 10.0
        self.center_dist = 10.0
        self.right_dist = 10.0

        self.safe_distance = 1.5
        self.danger_distance = 0.8

        self.timer = self.create_timer(0.1, self.control_loop)

        self.get_logger().info("Maze auto fly node started.")
    
    def clean_depth(self, region):

        region = region[np.isfinite(region)]

        region = region[region > 0.2]

        if region.size == 0:
            return 10.0

        return float(np.percentile(region, 5))

    def depth_callback(self, msg):
        
        try:
            depth = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='passthrough'
            )

            valid = depth[np.isfinite(depth)]
            valid = valid[valid > 0.1]

            if valid.size > 0:
                self.get_logger().info(
                    f"DEPTH RAW min:{np.min(valid):.2f} max:{np.max(valid):.2f}"
                )
            else:
                self.get_logger().warn("NO VALID DEPTH")

            h, w = depth.shape

            roi = depth[h//4:3*h//4, :]

            left = roi[:, :w//3]
            center = roi[:, w//3:2*w//3]
            right = roi[:, 2*w//3:]

            self.left_dist = self.clean_depth(left)
            self.center_dist = self.clean_depth(center)
            self.right_dist = self.clean_depth(right)

            self.get_logger().info(
                f"L={self.left_dist:.2f}, "
                f"C={self.center_dist:.2f}, "
                f"R={self.right_dist:.2f}"
            )

        except Exception as e:
            self.get_logger().error(f"Depth error: {e}")

    def control_loop(self):
        cmd = Twist()

        if self.center_dist < self.danger_distance:
            cmd.linear.x = 0.0

            if self.left_dist > self.right_dist + 0.3:
                cmd.angular.z = 0.8
                decision = "DANGER: TURN LEFT"
            else:
                cmd.angular.z = -0.8
                decision = "DANGER: TURN RIGHT"

        elif self.center_dist < self.safe_distance:
            cmd.linear.x = 0.15

            if self.left_dist > self.right_dist:
                cmd.angular.z = 0.5
                decision = "AVOID: LEFT"
            else:
                cmd.angular.z = -0.5
                decision = "AVOID: RIGHT"

        else:
            cmd.linear.x = 0.4
            cmd.angular.z = 0.0
            decision = "GO FORWARD"

        self.cmd_pub.publish(cmd)

        self.get_logger().info(
            f"L:{self.left_dist:.2f} C:{self.center_dist:.2f} R:{self.right_dist:.2f} | {decision}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = MazeAutoFly()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()