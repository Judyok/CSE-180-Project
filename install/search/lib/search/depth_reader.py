#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy

class DepthReader(Node):
    def __init__(self):
        super().__init__('depth_reader')
        
       sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)

        self.subscription = self.create_subscription(
            Image,
            '/rgbd_camera/depth_image'
            self.depth_callback.
            sensor_qos
        )

    def depth_callback(self, msg: Image):
        if msg.height == 0 or msg.width == 0:
            return
        if msg.encoding == '32FC1':
            dtype = np.float32
            scale = 1.0
        elif msg.encoding == '16UC1':
            dtype = np.uint16
            scale = 0.001 # mm -> m
        else:
            self.get_logger().warn(f"Unsupported depth encoding: {msg.encoding}")
            return
        
        elem_size = np.dtype(dtype).itemsize
        row_step = msg.step if msg.step > 0 else msg.width * elem_size
        row_elems = row_step // elem_size
        
        raw = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, row_elems)
        depth = raw[:, : msg.width].astype(np.float32) * scale
        
        r0 = max(0, msg.height // 2 - 2)
        r1 = min(msg.height, msg.height // 2 + 3)
        c0 = max(0, msg.width // 2 - 2)
        c1 = min(msg.width, msg.width // 2 + 3)

        center_depth = depth[r0:r1, c0:c1]
        valid_depths = center_depth[np.isfinite(center_depth) & (center_depth > 0.0)]

        if len(valid_depths) > 0:
            median_depth = float(np.median(valid_depths))
            self.get_logger().info(f'Median depth: {median_depth:.2f} meters')
        else:
            self.get_logger().info('No valid depth readings')


def main(args=None):
    rclpy.init(args=args)
    node = DepthReader()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()