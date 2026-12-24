import time

import cv2
import numpy as np
from rclpy.node import Node
import rclpy
from sensor_msgs.msg import CompressedImage, Image
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import PointCloud2
from rclpy.qos import QoSProfile, ReliabilityPolicy
from tf2_ros import Buffer, TransformListener
from rclpy.wait_for_message import wait_for_message
import ros2_numpy as rnp
from zeroshot_detector_segmenter import ZeroShotDetectorSegmenter
from . import pointcloud_utils as pc_utils
import copy

sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)


class PointCloudSegmentationNode(Node):

    def __init__(self):
        super().__init__('pointcloud_segmentation_node')
        self._init_ros_parameters()
        image_type = CompressedImage if self.use_compressed else Image
        self.image_subscriber = self.create_subscription(image_type, self.image_topic, self._image_callback, sensor_qos)
        self.pointcloud_subscriber = self.create_subscription(PointCloud2,
                                                              self.pointcloud_topic,
                                                              self._pointcloud_callback,
                                                              sensor_qos)
        self.cloud_pub = self.create_publisher(PointCloud2, '/camera_segmented_pointcloud', sensor_qos)

        self._init_camera_info_and_transform()

        self._last_image_frame = None
        self._last_pointcloud_frame = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.detector_segmenter = ZeroShotDetectorSegmenter(self.classes_file,
                                                            fp16=True,
                                                            detector_model="iSEE-Laboratory/llmdet_tiny")

    def _init_ros_parameters(self):
        self.lidar_frame = self.declare_parameter("lidar_frame", "lidar").value
        self.camera_frame = self.declare_parameter("camera_frame", "camera").value
        self.image_topic = self.declare_parameter("image_topic", "/camera/image_raw").value
        self.use_compressed = self.declare_parameter("use_compressed", False).value
        self.pointcloud_topic = self.declare_parameter("pointcloud_topic", "/camera/pointcloud").value
        self.camera_info_topic = self.declare_parameter("camera_info_topic", "/camera/camera_info").value
        self.classes_file = self.declare_parameter("classes_file", "./classes.txt").value

        self.get_logger().info("ROS parameters initialized.")
        self.get_logger().info("Camera frame: {}".format(self.camera_frame))
        self.get_logger().info("Lidar frame: {}".format(self.lidar_frame))
        self.get_logger().info("Image topic: {}".format(self.image_topic))
        self.get_logger().info("Pointcloud topic: {}".format(self.pointcloud_topic))
        self.get_logger().info("Camera info topic: {}".format(self.camera_info_topic))
        self.get_logger().info("Classes file: {}".format(self.classes_file))

        self._camera_intrinsics = np.asarray(self.declare_parameter("camera_intrinsics", None).value,
                                             dtype=np.float64).reshape(3, 3)
        self._dist_coeffs = np.asarray(self.declare_parameter("dist_coeffs", None).value, dtype=np.float64)

        if self._camera_intrinsics is None or self._dist_coeffs is None:
            print(
                "One of the camera intrinsics or distortion coefficients is declared as parameter. Did you forget to declare the other one ?"
            )
            raise RuntimeError(
                "Camera intrinsics or distortion coefficients should either both be declared or both be undeclared in ros parameters."
            )

        self._camera_to_lidar_transform = np.asarray(self.declare_parameter("camera_to_lidar_transform", None).value,
                                                     dtype=np.float64).reshape(4, 4)

    def _init_camera_info_and_transform(self):

        if self._camera_intrinsics is None:
            print(
                "Camera intrinsics not declared in Ros parameters. Waiting for camera info topic... timeout 5 seconds..."
            )
            self._camera_info = wait_for_message(CameraInfo, self.camera_info_topic, timeout_sec=5)
            if not self._camera_info:
                raise RuntimeError("Failed to get camera info from topic: {}".format(self.camera_info_topic))
            self._camera_intrinsics = np.asarray(self._camera_info.k, dtype=np.float64).reshape(3, 3)
            self._dist_coeffs = np.asarray(self._camera_info.d, dtype=np.float64)

        if self._camera_to_lidar_transform is None:
            print(
                "Camera to lidar transform not declared in Ros parameters. Looking up transform from configured camera frame : {} to lidar frame : {}..."
                .format(self.camera_frame, self.lidar_frame))
            try:
                print("Looking up transform from camera to lidar...")
                camera_to_lidar_transform = self.tf_buffer.lookup_transform(self.lidar_frame,
                                                                            self.camera_frame,
                                                                            rclpy.time.Time(),
                                                                            timeout=5)
                self._camera_to_lidar_transform = rnp.numpify(camera_to_lidar_transform.transform)
            except Exception as e:
                raise RuntimeError("Failed to get transform from camera to lidar: {}".format(e))

    def _image_callback(self, msg):
        if not isinstance(msg, CompressedImage):
            self._last_image_frame = rnp.numpify(msg)
            return

        data = np.frombuffer(msg.data, dtype=np.uint8)
        self._last_image_frame = None
        try:
            if data.size:
                self._last_image_frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except cv2.error as exc:
            self.get_logger().warning(f"Image decode failed: {exc}")
            return
        if self._last_image_frame is None:
            self.get_logger().warning("Invalid compressed image")

    def _pointcloud_callback(self, msg):
        self._last_pointcloud_frame = copy.deepcopy(msg)

    def run_segmentation(self):
        if self._last_image_frame is not None and self._last_pointcloud_frame is not None:
            # Process the synchronized image and pointcloud frames here
            # Todo: Use the image detection/segmentation pipeline here and crop the pointcloud accordingly
            results, masks, inference_ms = self.detector_segmenter.infer_frame(self._last_image_frame)
            segmented_pointcloud = pc_utils.point_clusters_from_image_masks(self._last_pointcloud_frame,
                                                                            masks,
                                                                            self._camera_to_lidar_transform,
                                                                            self._camera_intrinsics,
                                                                            self._dist_coeffs,
                                                                            return_as_list=False)
            self.cloud_pub.publish(segmented_pointcloud)
            self._last_pointcloud_frame = None
            self._last_image_frame = None


def main(args=None):
    rclpy.init(args=args)
    try:
        node = PointCloudSegmentationNode()
        try:
            while rclpy.ok():
                rclpy.spin_once(node)
                node.run_segmentation()
                time.sleep(0.01)
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
