import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import numpy as np


class ObstacleAvoidance(Node):

    def __init__(self):
        super().__init__('obstacle_avoidance')

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            '/camera/depth/image_raw',
            self.depth_callback,
            10
        )

    def depth_callback(self, msg):

        depth_image = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding='passthrough'
        )

        h, w = depth_image.shape

        left = depth_image[:, :w//3]
        center = depth_image[:, w//3:2*w//3]
        right = depth_image[:, 2*w//3:]

        left_min = np.nanmin(left)
        center_min = np.nanmin(center)
        right_min = np.nanmin(right)

        self.get_logger().info(
            f'L:{left_min:.2f} '
            f'C:{center_min:.2f} '
            f'R:{right_min:.2f}'
        )

        if center_min < 1.5:

            if left_min > right_min:
                self.get_logger().info('TURN LEFT')

            else:
                self.get_logger().info('TURN RIGHT')

        else:
            self.get_logger().info('GO FORWARD')


def main(args=None):

    rclpy.init(args=args)

    node = ObstacleAvoidance()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':
    main()