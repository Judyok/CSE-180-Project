
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import numpy as np
import cv2
from ultralytics import YOLO


class CameraReceiver(Node):

    def __init__(self):
        super().__init__('yolo_camera')

        self.model = YOLO(
            "/mnt/c/Users/Judith Okolo/Downloads/CSE 180/CSE180_Project/yolo11n.pt"
        )

        self.subscription = self.create_subscription(
            Image,
            '/rgbd_camera/image',
            self.image_callback,
            10
        )

        self.get_logger().info("YOLO is waiting for camera images...")

    def image_callback(self, msg):
        self.get_logger().info(
            f"Image received: {msg.width}x{msg.height}"
        )

        frame = np.frombuffer(
            msg.data, dtype=np.uint8
        ).reshape(msg.height, msg.width, 3)
        cv2.imshow("Robot Camera", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)

        results = self.model(frame, verbose=False)

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = self.model.names[class_id]
                confidence = float(box.conf[0])

                if label == "person":
                    self.get_logger().info(
                        f"PERSON DETECTED! Confidence: {confidence:.2f}"
                    )                    


def main(args=None):
    rclpy.init(args=args)
    node = CameraReceiver()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
