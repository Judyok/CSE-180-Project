#!/usr/bin/env python3
import time
import cv2
import rclpy
import numpy as np
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from rclpy.node import Node
from sensor_msgs.msg import Image
from ultralytics import YOLO


class CameraReceiver(Node):

    def __init__(self):
        super().__init__('yolo_camera')
        
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('max_fps', 4.0)
        self.declare_parameter('model_path', 'yolo11n.pt')
        self.declare_parameter('detection_topic', '/detector')
        self.declare_parameter('image_topic', '/rgbd_camera/image')
        
        self.conf_threshold = float(self.get_parameter('confidence_threshold').value)
        max_fps = float(self.get_parameter('max_fps').value)
        self.min_period = (1.0 / max_fps) if max_fps > 0.0 else 0.0
        self.last_process_time = 0.0
        
        model_path = str(self.get_parameter('model_path').value)
        image_topic = str(self.get_parameter('image_topic').value)
        detection_topic = str(self.get_parameter('detection_topic').value)
        self.model = YOLO(model_path)

        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            10,
        )
        self.detection_pub = self.create_publisher(
            Detection2DArray,
            detection_topic,
            10,
        )

        self.get_logger().info("YOLO is waiting for camera images...")

    def _msg_to_rgb(self, msg: Image):
        if msg.encoding not in ('rgb8', 'bgr8'):
            self.get_logger().warn(f"Unsupported image encoding: {msg.encoding}")
            return None
        
        row_step = msg.step if msg.step > 0 else msg.width * 3
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, row_step)
        rgb = arr[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == 'bgr8':
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        return rgb.copy()
    
    def image_callback(self, msg: Image):
        now = time.monotonic()
        if (now - self.last_process_time) < self.min_period:
            return
        self.last_process_time = now
        frame_rgb = self._msg_to_rgb(msg)
        if frame_rgb is None:
            return
        
        results = self.model(frame_rgb, conf=self.conf_threshold, verbose=False)
        out_msg = Detection2DArray()
        out_msg.header = msg.header

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = self.model.names[class_id]
                confidence = float(box.conf[0])
                
                if label != 'person' or confidence < self.conf_threshold:
                    continue
                
                cx, cy, w, h = [float(v) for v in box.xywh[0]]
                
                det = Detection2D()
                det.header = msg.header
                det.bbox.center.position.x = cx
                det.bbox.center.position.y = cy
                det.bbox.size_x = w
                det.bbox.size_y = h
                
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = label
                hyp.hypothesis.score = confidence
                det.results.append(hyp)
                
                out_msg.detections.append(det)
        self.detection_pub.publish(out_msg)                 

def main(args=None):
    rclpy.init(args=args)
    node = CameraReceiver()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
