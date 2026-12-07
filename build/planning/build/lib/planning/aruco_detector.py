import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


ARUCO_DICTS = {
    'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
    'DICT_4X4_100': cv2.aruco.DICT_4X4_100,
    'DICT_5X5_50': cv2.aruco.DICT_5X5_50,
    'DICT_5X5_100': cv2.aruco.DICT_5X5_100,
    'DICT_6X6_50': cv2.aruco.DICT_6X6_50,
    'DICT_6X6_100': cv2.aruco.DICT_6X6_100,
}


class ArucoCupDetector(Node):
    def __init__(self):
        super().__init__('aruco_cup_detector')

        self.target_frame = self.declare_parameter('target_frame', 'base_link').value
        self.image_topic = self.declare_parameter('image_topic', '/camera/camera/color/image_raw').value
        self.camera_info_topic = self.declare_parameter(
            'camera_info_topic', '/camera/camera/color/camera_info'
        ).value
        self.marker_length = float(self.declare_parameter('marker_length', 0.05).value)
        dict_name = self.declare_parameter('aruco_dict', 'DICT_5X5_50').value
        tag_ids = self.declare_parameter('tag_ids', [1, 2, 3]).value
        self.tag_ids = [int(i) for i in tag_ids]

        dict_id = ARUCO_DICTS.get(dict_name, cv2.aruco.DICT_4X4_50)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        if hasattr(cv2.aruco, 'DetectorParameters'):
            self.detector_params = cv2.aruco.DetectorParameters()
            self.detector = (
                cv2.aruco.ArucoDetector(self.aruco_dict, self.detector_params)
                if hasattr(cv2.aruco, 'ArucoDetector')
                else None
            )
        else:
            self.detector_params = cv2.aruco.DetectorParameters_create()
            self.detector = None

        self.bridge = CvBridge()
        self.camera_matrix = None
        self.dist_coeffs = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.info_sub = self.create_subscription(
            CameraInfo, self.camera_info_topic, self.camera_info_callback, 10
        )
        self.image_sub = self.create_subscription(
            Image, self.image_topic, self.image_callback, 1
        )

        self.cup_pubs = {
            tag_id: self.create_publisher(PointStamped, f'/cup_{tag_id}_pose', 1)
            for tag_id in self.tag_ids
        }
        self.vis_pub = self.create_publisher(MarkerArray, '/aruco_markers', 1)

        self.get_logger().info(
            f'ArucoCupDetector listening on {self.image_topic} for tags {self.tag_ids} '
            f'using {dict_name}'
        )

    def camera_info_callback(self, msg: CameraInfo):
        if len(msg.k) == 9 and np.any(msg.k):
            self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.dist_coeffs = np.array(msg.d, dtype=np.float64) if len(msg.d) > 0 else np.zeros(5)

    def _detect_markers(self, gray: np.ndarray):
        if self.detector is not None:
            return self.detector.detectMarkers(gray)
        return cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.detector_params)

    def _estimate_marker_tvec_cam(self, corners_i: np.ndarray):
        half = self.marker_length / 2.0
        obj_points = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float64,
        )
        img_points = corners_i.reshape(4, 2).astype(np.float64)
        ok, _, tvec = cv2.solvePnP(
            obj_points, img_points, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok:
            return None
        return tvec.reshape(3)

    def _transform_point_to_target(self, pt_cam: np.ndarray, source_frame: str, stamp):
        try:
            tf = self.tf_buffer.lookup_transform(self.target_frame, source_frame, Time())
        except TransformException as ex:
            self.get_logger().warn(
                f'TF lookup {source_frame} -> {self.target_frame} failed: {ex}',
                throttle_duration_sec=2.0,
            )
            return None

        t = tf.transform.translation
        q = tf.transform.rotation
        rot_mat = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        trans_vec = np.array([t.x, t.y, t.z], dtype=np.float64)
        pt_target = rot_mat @ pt_cam + trans_vec

        out = PointStamped()
        out.header.frame_id = self.target_frame
        out.header.stamp = stamp
        out.point.x = float(pt_target[0])
        out.point.y = float(pt_target[1])
        out.point.z = float(pt_target[2])
        return out

    def image_callback(self, msg: Image):
        if self.camera_matrix is None:
            self.get_logger().warn('Waiting for camera_info...', throttle_duration_sec=2.0)
            return

        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detect_markers(gray)
        if ids is None or len(ids) == 0:
            self.get_logger().info(
                'No ArUco markers detected in the camera image.',
                throttle_duration_sec=3.0,
            )
            return

        detected_ids = [int(raw_id) for raw_id in ids.flatten()]
        self.get_logger().info(
            f'Detected ArUco marker IDs: {detected_ids}',
            throttle_duration_sec=2.0,
        )
        source_frame = msg.header.frame_id or 'camera_color_optical_frame'
        marker_array = MarkerArray()

        for idx, tag_id in enumerate(detected_ids):
            if tag_id not in self.cup_pubs:
                continue

            tvec = self._estimate_marker_tvec_cam(corners[idx])
            if tvec is None:
                self.get_logger().warn(
                    f'Could not estimate pose for ArUco marker {tag_id}.',
                    throttle_duration_sec=2.0,
                )
                continue

            pt_base = self._transform_point_to_target(tvec, source_frame, msg.header.stamp)
            if pt_base is None:
                continue

            self.cup_pubs[tag_id].publish(pt_base)

            m = Marker()
            m.header = pt_base.header
            m.ns = 'cup_tags'
            m.id = tag_id
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position = pt_base.point
            m.pose.orientation.w = 1.0
            m.scale.x = 0.025
            m.scale.y = 0.025
            m.scale.z = 0.025
            m.color.r = 0.1
            m.color.g = 0.9
            m.color.b = 0.2
            m.color.a = 0.9
            marker_array.markers.append(m)

        if marker_array.markers:
            self.vis_pub.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoCupDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()