import time

import numpy as np
from rclpy.node import Node
import rclpy
from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import PointCloud2
from rclpy.qos import QoSProfile
from tf2_ros import Buffer, TransformListener
from rclpy.wait_for_message import wait_for_message
import ros2_numpy as rnp
from pointcloud_utils import crop_pointcloud2_from_image_masks

sensor_qos = QoSProfile(depth=10).best_effort()


class PointCloudSegmentationNode(Node):

    def __init__(self):
        super().__init__('pointcloud_segmentation_node')
        self.image_subscriber = self.create_subscription(Image, '/camera/image_raw', self.image_callback, sensor_qos)
        self.pointcloud_subscriber = self.create_subscription(PointCloud2,
                                                              '/camera/pointcloud',
                                                              self.pointcloud_callback,
                                                              sensor_qos)
        self.timer = self.create_timer(0.1, self.timer_callback)

        self._init_ros_parameters()
        self._init_camera_info_and_transform()

        self._last_image_frame = None
        self._last_pointcloud_frame = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def _init_ros_parameters(self):
        self.lidar_frame = self.declare_parameter("lidar_frame", "lidar").value
        self.camera_frame = self.declare_parameter("camera_frame", "camera").value
        self.camera_info_topic = self.declare_parameter("camera_info_topic", "/camera/camera_info").value

    def _init_camera_info_and_transform(self):

        print("Waiting for camera info... timeout 5 seconds...")
        self._camera_info = wait_for_message(CameraInfo, self.camera_info_topic, timeout_sec=5)
        if not self._camera_info:
            raise RuntimeError("Failed to get camera info from topic: {}".format(self.camera_info_topic))
        self._camera_intrinsics = np.asarray(self._camera_info.k, dtype=np.float64).reshape(3, 3)
        self._dist_coeffs = np.asarray(self._camera_info.d, dtype=np.float64)
        try:
            camera_to_lidar_transform = self.tf_buffer.lookup_transform(self.lidar_frame,
                                                                        self.camera_frame,
                                                                        rclpy.time.Time(),
                                                                        timeout=5)
            self._camera_to_lidar_transform = rnp.numpify(camera_to_lidar_transform.transform)
        except Exception as e:
            raise RuntimeError("Failed to get transform from camera to lidar: {}".format(e))

    def image_callback(self, msg):
        self._last_image_frame = msg

    def pointcloud_callback(self, msg):
        self._last_pointcloud_frame = msg

    def timer_callback(self):
        if self._last_image_frame is not None and self._last_pointcloud_frame is not None:
            # Process the synchronized image and pointcloud frames here
            # Todo: Use the image detection/segmentation pipeline here and crop the pointcloud accordingly
            pass


if __name__ == '__main__':
    rclpy.init()
    node = PointCloudSegmentationNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
