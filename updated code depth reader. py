
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import numpy as np


class DepthReader(Node):
    def __init__(self):
        super().__init__('depth_reader')

        self.subscription = self.create_subscription(
            Image,
            '/rgbd_camera/depth_image',
            self.depth_callback,
            10
        )

    def depth_callback(self, msg):
        depth = np.frombuffer(
            msg.data,
            dtype=np.float32
        ).reshape(msg.height, msg.width)

        # center_depth = depth[msg.height // 2, msg.width // 2]

        # self.get_logger().info(
        #     f'Center pixel depth: {center_depth:.2f}'
        # )

        center_depth = depth[
            msg.height // 2 - 2 : msg.height // 2 + 3,
            msg.width // 2 - 2 : msg.width // 2 + 3
        ]

        valid_depths = center_depth[np.isfinite(center_depth)]

        if len(valid_depths) > 0:
            median_depth = np.median(valid_depths)
            self.get_logger().info(
                f'Median depth: {median_depth:.2f} meters'
            )
        else:
            self.get_logger().info('No valid depth readings')


def main():
    rclpy.init()
    node = DepthReader()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
