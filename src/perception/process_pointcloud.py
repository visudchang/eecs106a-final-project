import cv2
from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
from tf2_ros import Buffer, TransformException, TransformListener
from tf2_sensor_msgs.tf2_sensor_msgs import do_transform_cloud
from visualization_msgs.msg import Marker, MarkerArray


class TapePointCloudNode(Node):
    def __init__(self):
        super().__init__('process_pointcloud')
        self.target_frame = self.declare_parameter('target_frame', 'base_link').value
        self.max_y = float(self.declare_parameter('max_y', 0.59).value)
        self.min_z = float(self.declare_parameter('min_z', -0.18).value)
        self.max_z = float(self.declare_parameter('max_z', 0.15).value)

        # HSV range for blue tape in OpenCV (H: 0..179, S: 0..255, V: 0..255)
        self.tape_h_min = int(self.declare_parameter('tape_h_min', 100).value)
        self.tape_h_max = int(self.declare_parameter('tape_h_max', 130).value)
        self.tape_s_min = int(self.declare_parameter('tape_s_min', 120).value)
        self.tape_v_min = int(self.declare_parameter('tape_v_min', 50).value)
        self.tape_min_points = int(self.declare_parameter('tape_min_points', 30).value)

        self.add_on_set_parameters_callback(self._on_parameter_update)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.pc_sub = self.create_subscription(
            PointCloud2,
            '/camera/camera/depth/color/points',
            self.pointcloud_callback,
            10,
        )

        self.tape_pose_pub = self.create_publisher(PointStamped, '/tape_pose', 1)
        self.tape_points_pub = self.create_publisher(PointCloud2, '/tape_points', 1)
        self.bounds_pub = self.create_publisher(MarkerArray, '/filter_planes', 1)

        self.get_logger().info('TapePointCloudNode ready for blue tape localization')

    def pointcloud_callback(self, msg: PointCloud2):
        source_frame = msg.header.frame_id
        if not source_frame:
            self.get_logger().warn('PointCloud2 missing header.frame_id', throttle_duration_sec=2.0)
            return

        try:
            tf = self.tf_buffer.lookup_transform(self.target_frame, source_frame, Time())
        except TransformException as ex:
            self.get_logger().warn(
                f'Could not transform {source_frame} to {self.target_frame}: {ex}',
                throttle_duration_sec=2.0,
            )
            return

        transformed_cloud = do_transform_cloud(msg, tf)
        self.publish_filter_planes(transformed_cloud.header)

        raw_points = pc2.read_points(
            transformed_cloud,
            field_names=('x', 'y', 'z'),
            skip_nans=True,
        )
        points_base = np.column_stack(
            (raw_points['x'], raw_points['y'], raw_points['z'])
        ).astype(np.float32, copy=False)

        if points_base.size == 0:
            return

        hsv = self.point_colors_hsv(msg)
        if hsv is None or len(hsv) != len(points_base):
            return

        self.find_tape(points_base, hsv, transformed_cloud.header)

    def point_colors_hsv(self, msg: PointCloud2):
        if 'rgb' not in [f.name for f in msg.fields]:
            return None

        pts = pc2.read_points(msg, field_names=('x', 'y', 'z', 'rgb'), skip_nans=False)
        valid = ~(np.isnan(pts['x']) | np.isnan(pts['y']) | np.isnan(pts['z']))
        packed = np.ascontiguousarray(pts['rgb'][valid], dtype=np.float32).view(np.uint32)
        rgb = np.stack(
            [(packed >> 16) & 255, (packed >> 8) & 255, packed & 255],
            axis=1,
        ).astype(np.uint8)

        hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        return hsv

    def find_tape(self, points_base: np.ndarray, hsv: np.ndarray, header):
        mask = (
            (hsv[:, 0] >= self.tape_h_min)
            & (hsv[:, 0] <= self.tape_h_max)
            & (hsv[:, 1] >= self.tape_s_min)
            & (hsv[:, 2] >= self.tape_v_min)
            & (points_base[:, 2] >= self.min_z)
            & (points_base[:, 2] <= self.max_z)
            & (points_base[:, 1] <= self.max_y)
        )
        tape_points = points_base[mask]

        if len(tape_points) < self.tape_min_points:
            return

        self.tape_points_pub.publish(pc2.create_cloud_xyz32(header, tape_points.tolist()))

        tape_pose = PointStamped()
        tape_pose.header = header
        tape_pose.point.x = float(tape_points[:, 0].mean())
        tape_pose.point.y = float(tape_points[:, 1].mean())
        tape_pose.point.z = float(tape_points[:, 2].mean())
        self.tape_pose_pub.publish(tape_pose)

    def publish_filter_planes(self, header):
        marker_array = MarkerArray()

        def create_plane(marker_id, x, y, z, scale_x, scale_y, scale_z, r, g, b):
            m = Marker()
            m.header = header
            m.ns = 'filter_bounds'
            m.id = marker_id
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = float(x)
            m.pose.position.y = float(y)
            m.pose.position.z = float(z)
            m.pose.orientation.w = 1.0
            m.scale.x = float(scale_x)
            m.scale.y = float(scale_y)
            m.scale.z = float(scale_z)
            m.color.r = float(r)
            m.color.g = float(g)
            m.color.b = float(b)
            m.color.a = 0.35
            return m

        span = 2.0
        thickness = 0.002
        marker_array.markers.append(create_plane(0, 0.0, 0.0, self.min_z, span, span, thickness, 1.0, 0.0, 0.0))
        marker_array.markers.append(create_plane(1, 0.0, 0.0, self.max_z, span, span, thickness, 0.0, 1.0, 0.0))
        marker_array.markers.append(create_plane(2, 0.0, self.max_y, 0.0, span, thickness, span, 0.0, 0.0, 1.0))
        self.bounds_pub.publish(marker_array)

    def _on_parameter_update(self, params):
        new_min_z = self.min_z
        new_max_z = self.max_z
        new_max_y = self.max_y
        int_updates = {}

        for param in params:
            if param.name == 'min_z' and param.type_ == Parameter.Type.DOUBLE:
                new_min_z = float(param.value)
            elif param.name == 'max_z' and param.type_ == Parameter.Type.DOUBLE:
                new_max_z = float(param.value)
            elif param.name == 'max_y' and param.type_ == Parameter.Type.DOUBLE:
                new_max_y = float(param.value)
            elif param.name in (
                'tape_h_min',
                'tape_h_max',
                'tape_s_min',
                'tape_v_min',
                'tape_min_points',
            ):
                int_updates[param.name] = int(param.value)

        if new_min_z > new_max_z:
            return SetParametersResult(successful=False, reason='min_z must be <= max_z')

        h_min = int_updates.get('tape_h_min', self.tape_h_min)
        h_max = int_updates.get('tape_h_max', self.tape_h_max)
        if h_min > h_max:
            return SetParametersResult(successful=False, reason='tape_h_min must be <= tape_h_max')

        self.min_z = new_min_z
        self.max_z = new_max_z
        self.max_y = new_max_y
        for k, v in int_updates.items():
            setattr(self, k, v)

        return SetParametersResult(successful=True)


def main(args=None):
    rclpy.init(args=args)
    node = TapePointCloudNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()