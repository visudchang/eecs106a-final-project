from geometry_msgs.msg import TransformStamped
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from tf2_ros import StaticTransformBroadcaster


class ConstantTransformPublisher(Node):
    def __init__(self):
        super().__init__('constant_tf_publisher')
        self.br = StaticTransformBroadcaster(self)

        # Homogeneous transform G: wrist_3_link -> camera_depth_optical_frame
        G = np.array(
            [
                [1.0, 0.0, 0.0, -0.025],
                [0.0, 1.0, 0.0, 0.13],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        q = R.from_matrix(G[:3, :3]).as_quat()  # [x, y, z, w]

        self.transform = TransformStamped()
        self.transform.header.frame_id = 'wrist_3_link'
        self.transform.child_frame_id = 'camera_depth_optical_frame'

        self.transform.transform.translation.x = float(G[0, 3])
        self.transform.transform.translation.y = float(G[1, 3])
        self.transform.transform.translation.z = float(G[2, 3])

        self.transform.transform.rotation.x = float(q[0])
        self.transform.transform.rotation.y = float(q[1])
        self.transform.transform.rotation.z = float(q[2])
        self.transform.transform.rotation.w = float(q[3])

        self.get_logger().info(
            f'Broadcasting {self.transform.header.frame_id} -> {self.transform.child_frame_id} '
            f't=({G[0, 3]:.3f}, {G[1, 3]:.3f}, {G[2, 3]:.3f}), q={q}'
        )
        self.timer = self.create_timer(0.05, self.broadcast_tf)

    def broadcast_tf(self):
        self.transform.header.stamp = self.get_clock().now().to_msg()
        self.br.sendTransform(self.transform)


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