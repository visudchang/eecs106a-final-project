from geometry_msgs.msg import Transform, TransformStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener


def _transform_matrix(transform: Transform) -> np.ndarray:
    translation = transform.translation
    rotation = transform.rotation
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = R.from_quat(
        [rotation.x, rotation.y, rotation.z, rotation.w]
    ).as_matrix()
    matrix[:3, 3] = [translation.x, translation.y, translation.z]
    return matrix


class ConstantTransformPublisher(Node):
    def __init__(self):
        super().__init__('constant_tf_publisher')
        self.br = StaticTransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Preserve the calibrated wrist-to-depth-optical pose while mounting
        # the camera root so RealSense's color and depth frames stay connected.
        self.wrist_to_depth_optical = np.array(
            [
                [1.0, 0.0, 0.0, -0.025],
                [0.0, 1.0, 0.0, 0.13],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        self._published = False
        self.timer = self.create_timer(0.1, self._publish_camera_mount)

    def _publish_camera_mount(self):
        if self._published:
            return

        try:
            camera_to_depth_optical = self.tf_buffer.lookup_transform(
                'camera_link',
                'camera_depth_optical_frame',
                Time(),
            )
        except TransformException as exc:
            self.get_logger().warn(
                f'Waiting for RealSense camera_link to depth-optical transform: {exc}',
                throttle_duration_sec=2.0,
            )
            return

        wrist_to_camera = self.wrist_to_depth_optical @ np.linalg.inv(
            _transform_matrix(camera_to_depth_optical.transform)
        )
        q = R.from_matrix(wrist_to_camera[:3, :3]).as_quat()

        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = 'wrist_3_link'
        transform.child_frame_id = 'camera_link'
        transform.transform.translation.x = float(wrist_to_camera[0, 3])
        transform.transform.translation.y = float(wrist_to_camera[1, 3])
        transform.transform.translation.z = float(wrist_to_camera[2, 3])
        transform.transform.rotation.x = float(q[0])
        transform.transform.rotation.y = float(q[1])
        transform.transform.rotation.z = float(q[2])
        transform.transform.rotation.w = float(q[3])
        self.br.sendTransform(transform)
        self._published = True
        self.timer.cancel()

        self.get_logger().info(
            f'Broadcasting {transform.header.frame_id} -> {transform.child_frame_id} '
            f't=({wrist_to_camera[0, 3]:.3f}, {wrist_to_camera[1, 3]:.3f}, '
            f'{wrist_to_camera[2, 3]:.3f}), q={q}'
        )


def main(args=None):
    rclpy.init(args=args)
    node = ConstantTransformPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()