import os
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
import rclpy
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive
import yaml


def _resolve_default_config() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    local_cfg = os.path.normpath(os.path.join(here, '..', 'config', 'obstacles.yaml'))
    if os.path.exists(local_cfg):
        return local_cfg
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('planning'), 'config', 'obstacles.yaml')
    except Exception:
        return local_cfg


def _box(obj_id: str, frame: str, size, center, operation: int = CollisionObject.ADD) -> CollisionObject:
    co = CollisionObject()
    co.id = obj_id
    co.header.frame_id = frame
    co.operation = operation
    prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size])
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in center)
    pose.orientation.w = 1.0
    co.primitives.append(prim)
    co.primitive_poses.append(pose)
    return co


class PlanningSceneObstacles(Node):
    def __init__(self):
        super().__init__('planning_scene_obstacles')
        self.declare_parameter('obstacles_config', _resolve_default_config())
        self.default_frame = self.declare_parameter('frame_id', 'base_link').value
        self._cfg_path = self.get_parameter('obstacles_config').get_parameter_value().string_value

        self._cli = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self._done = False
        self._future = None
        self.create_timer(1.0, self._apply_once)

    def _apply_once(self):
        if self._done:
            return
        if self._future is not None:
            if not self._future.done():
                return
            try:
                res = self._future.result()
            except Exception as exc:
                self.get_logger().error(f'ApplyPlanningScene failed: {exc}')
            else:
                if res and res.success:
                    self._done = True
                    self.get_logger().info(f'Applied obstacles from {self._cfg_path}')
                else:
                    self.get_logger().error('ApplyPlanningScene returned unsuccessful')
            self._future = None
            return

        if not self._cli.service_is_ready():
            return

        try:
            with open(self._cfg_path, encoding='utf-8') as f:
                cfg = yaml.safe_load(f) or {}
        except FileNotFoundError:
            self.get_logger().warn(f'Obstacles config not found: {self._cfg_path}')
            self._done = True
            return

        frame = cfg.get('frame_id', self.default_frame)
        self.default_frame = frame
        scene = PlanningScene(is_diff=True)

        for w in cfg.get('world_obstacles', []):
            scene.world.collision_objects.append(
                _box(w['id'], frame, w['size'], w['center'], CollisionObject.ADD)
            )

        attached = cfg.get('attached_obstacles', [])
        if attached:
            scene.robot_state.is_diff = True
            for a in attached:
                link = a.get('link_name', 'wrist_3_link')
                aco = AttachedCollisionObject(
                    link_name=link,
                    object=_box(a['id'], link, a['size'], a['center'], CollisionObject.ADD),
                    touch_links=list(a.get('touch_links', [link])),
                )
                scene.robot_state.attached_collision_objects.append(aco)

        self._future = self._cli.call_async(ApplyPlanningScene.Request(scene=scene))


def main():
    rclpy.init()
    node = PlanningSceneObstacles()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()