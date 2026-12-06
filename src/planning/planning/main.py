import copy
from builtin_interfaces.msg import Duration as MsgDuration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PointStamped, Pose, PoseStamped
from moveit_msgs.msg import CollisionObject, Constraints, JointConstraint, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetPositionIK
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

try:
    from planning.ik import IKPlanner as _ExternalIKPlanner
except ImportError:
    _ExternalIKPlanner = None


def _scale_joint_trajectory(traj: JointTrajectory, speed_scale: float) -> JointTrajectory:
    """Scale a JointTrajectory by speed_scale in (0, 1], e.g. 0.5 = 2x longer duration."""
    scale = max(0.05, min(1.0, float(speed_scale)))
    if scale >= 0.999:
        return traj

    scaled = copy.deepcopy(traj)
    time_factor = 1.0 / scale
    vel_factor = scale
    acc_factor = scale * scale

    for pt in scaled.points:
        total_ns = pt.time_from_start.sec * 1_000_000_000 + pt.time_from_start.nanosec
        new_ns = int(round(total_ns * time_factor))
        pt.time_from_start.sec = new_ns // 1_000_000_000
        pt.time_from_start.nanosec = new_ns % 1_000_000_000

        if pt.velocities:
            pt.velocities = [v * vel_factor for v in pt.velocities]
        if pt.accelerations:
            pt.accelerations = [a * acc_factor for a in pt.accelerations]

    return scaled


class _FallbackIKPlanner:
    def __init__(self, node: Node, vel_scale: float = 0.5, acc_scale: float = 0.5):
        self.node = node
        self.vel_scale = vel_scale
        self.acc_scale = acc_scale
        self.ik_client = node.create_client(GetPositionIK, '/compute_ik')
        self.plan_client = node.create_client(GetMotionPlan, '/plan_kinematic_path')

    def compute_ik(
        self,
        current_joint_state: JointState,
        x: float,
        y: float,
        z: float,
        qx: float = 0.0,
        qy: float = 1.0,
        qz: float = 0.0,
        qw: float = 0.0,
    ):
        if not self.ik_client.wait_for_service(timeout_sec=3.0):
            return None
        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)
        pose.pose.orientation.x = float(qx)
        pose.pose.orientation.y = float(qy)
        pose.pose.orientation.z = float(qz)
        pose.pose.orientation.w = float(qw)

        req = GetPositionIK.Request()
        req.ik_request.group_name = 'ur_manipulator'
        req.ik_request.ik_link_name = 'tool0'
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout = MsgDuration(sec=5)
        req.ik_request.robot_state.joint_state = current_joint_state
        req.ik_request.pose_stamped = pose

        fut = self.ik_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=6.0)
        res = fut.result()
        if res is None or res.error_code.val != res.error_code.SUCCESS:
            return None
        return res.solution.joint_state

    def plan_to_joints(self, target_joint_state: JointState):
        if not self.plan_client.wait_for_service(timeout_sec=3.0):
            return None
        req = GetMotionPlan.Request()
        req.motion_plan_request.group_name = 'ur_manipulator'
        req.motion_plan_request.allowed_planning_time = 5.0
        req.motion_plan_request.planner_id = 'RRTConnectkConfigDefault'
        req.motion_plan_request.max_velocity_scaling_factor = float(self.vel_scale)
        req.motion_plan_request.max_acceleration_scaling_factor = float(self.acc_scale)

        constraints = Constraints()
        for name, pos in zip(target_joint_state.name, target_joint_state.position):
            constraints.joint_constraints.append(
                JointConstraint(
                    joint_name=name,
                    position=float(pos),
                    tolerance_above=0.01,
                    tolerance_below=0.01,
                    weight=1.0,
                )
            )
        req.motion_plan_request.goal_constraints.append(constraints)

        fut = self.plan_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=6.0)
        res = fut.result()
        if res is None or res.motion_plan_response.error_code.val != 1:
            return None
        return res.motion_plan_response.trajectory


TAPE_SETTLE_SEC = 1.0
CUP_SETTLE_SEC = 1.0

# Physical dimensions (meters) — verify on hardware
GRIPPER_LENGTH = 0.14        # wrist_3_link to fingertips
CUP_HEIGHT = 0.10            # height of inverted cup from base rim to top ArUco tag
CUP_DIAMETER = 0.075         # outer diameter of cup
CUP_GAP = 0.015              # spacing between Cup 1 and Cup 2
PRE_GRASP_CLEARANCE = 0.05   # fingertip clearance above top of cup before descending
TABLE_CLEARANCE = 0.01       # minimum fingertip clearance above support during grasp
PLACE_RELEASE_OFFSET = 0.003 # small vertical buffer (m) above support surface at release

# Motion scaling defaults (0.5 = 50% speed scale)
VELOCITY_SCALE = 0.50
ACCELERATION_SCALE = 0.50

# Calibration / frame conventions — verify on your setup
OFFSET_X = 0.01
OFFSET_Y = 0.125
RIGHT_SIGN_X = -1.0          # -1.0 = -X is to the right; set to +1.0 if +X is right


class PyramidTestRunner(Node):
    def __init__(self):
        super().__init__('pyramid_test_runner')

        self.test_mode = str(self.declare_parameter('test_mode', 'all').value).lower()
        self.cup_height = float(self.declare_parameter('cup_height', CUP_HEIGHT).value)
        self.cup_diameter = float(self.declare_parameter('cup_diameter', CUP_DIAMETER).value)
        self.cup_gap = float(self.declare_parameter('cup_gap', CUP_GAP).value)
        self.gripper_length = float(self.declare_parameter('gripper_length', GRIPPER_LENGTH).value)
        self.place_release_offset = float(
            self.declare_parameter('place_release_offset', PLACE_RELEASE_OFFSET).value
        )
        self.velocity_scale = float(
            self.declare_parameter('velocity_scale', VELOCITY_SCALE).value
        )
        self.acceleration_scale = float(
            self.declare_parameter('acceleration_scale', ACCELERATION_SCALE).value
        )
        self.offset_x = float(self.declare_parameter('offset_x', OFFSET_X).value)
        self.offset_y = float(self.declare_parameter('offset_y', OFFSET_Y).value)
        self.right_sign_x = float(self.declare_parameter('right_sign_x', RIGHT_SIGN_X).value)

        self.add_on_set_parameters_callback(self._on_parameter_change)

        self.cup_1_sub = self.create_subscription(PointStamped, '/cup_1_pose', self._on_cup_1, 1)
        self.cup_2_sub = self.create_subscription(PointStamped, '/cup_2_pose', self._on_cup_2, 1)
        self.cup_3_sub = self.create_subscription(PointStamped, '/cup_3_pose', self._on_cup_3, 1)
        self.tape_sub = self.create_subscription(PointStamped, '/tape_pose', self._on_tape, 1)
        self.joint_state_sub = self.create_subscription(JointState, '/joint_states', self._on_joint_state, 1)

        self.exec_ac = ActionClient(
            self,
            FollowJointTrajectory,
            '/scaled_joint_trajectory_controller/follow_joint_trajectory',
        )
        self.gripper_cli = self.create_client(Trigger, '/toggle_gripper')
        self.switch_cli = self.create_client(SwitchController, '/controller_manager/switch_controller')
        self.scene_cli = self.create_client(ApplyPlanningScene, '/apply_planning_scene')

        self.ik_planner = (
            _ExternalIKPlanner()
            if _ExternalIKPlanner is not None
            else _FallbackIKPlanner(self, self.velocity_scale, self.acceleration_scale)
        )

        self.joint_state = None
        self.start_joints = None
        self.tape_pose = None
        self.grasp_height = None

        self.latest_cup_poses = {1: None, 2: None, 3: None}
        self.cup_1_placed_pos = None  # (x, y, table_z)
        self.cup_2_placed_pos = None  # (x, y, table_z)

        self.waiting_for = None
        self.wait_until_time = None
        self.job_queue = []
        self._busy = False

        self.create_timer(3.0, self._watchdog_timer)
        self._switch_to_trajectory_controller()
        self._build_test_queue()
        self.execute_jobs()

    def _on_parameter_change(self, params):
        for p in params:
            if p.name == 'place_release_offset' and p.type_ in (
                Parameter.Type.DOUBLE,
                Parameter.Type.INTEGER,
            ):
                self.place_release_offset = float(p.value)
                self.get_logger().info(
                    f'Updated place_release_offset to {self.place_release_offset:.4f} m'
                )
            elif p.name == 'velocity_scale' and p.type_ in (
                Parameter.Type.DOUBLE,
                Parameter.Type.INTEGER,
            ):
                self.velocity_scale = max(0.05, min(1.0, float(p.value)))
                self.get_logger().info(f'Updated velocity_scale to {self.velocity_scale:.2f}')
            elif p.name == 'acceleration_scale' and p.type_ in (
                Parameter.Type.DOUBLE,
                Parameter.Type.INTEGER,
            ):
                self.acceleration_scale = max(0.05, min(1.0, float(p.value)))
                self.get_logger().info(
                    f'Updated acceleration_scale to {self.acceleration_scale:.2f}'
                )
        return SetParametersResult(successful=True)

    def _on_joint_state(self, msg: JointState):
        self.joint_state = msg
        if self.start_joints is None:
            self.start_joints = copy.deepcopy(msg)
            self.get_logger().info('Recorded initial start_joints pose.')

    def _on_tape(self, msg: PointStamped):
        if self.waiting_for != 'tape':
            return
        if self.wait_until_time and Time.from_msg(msg.header.stamp) < self.wait_until_time:
            return
        self.waiting_for = None
        self.tape_pose = msg
        self.get_logger().info(
            f'Fresh /tape_pose at ({msg.point.x:.3f}, {msg.point.y:.3f}, {msg.point.z:.3f})'
        )
        self.execute_jobs()

    def _on_cup_1(self, msg: PointStamped):
        self.latest_cup_poses[1] = msg
        self._handle_cup_detection(1, msg)

    def _on_cup_2(self, msg: PointStamped):
        self.latest_cup_poses[2] = msg
        self._handle_cup_detection(2, msg)

    def _on_cup_3(self, msg: PointStamped):
        self.latest_cup_poses[3] = msg
        self._handle_cup_detection(3, msg)

    def _handle_cup_detection(self, cup_id: int, msg: PointStamped):
        expected = f'cup_{cup_id}'
        if self.waiting_for != expected:
            return
        if self.wait_until_time and Time.from_msg(msg.header.stamp) < self.wait_until_time:
            return
        self.waiting_for = None
        self.get_logger().info(
            f'Detected Cup {cup_id} tag at ({msg.point.x:.3f}, {msg.point.y:.3f}, {msg.point.z:.3f})'
        )
        self._enqueue_pick_and_place(cup_id, msg)
        self.execute_jobs()

    def _build_test_queue(self):
        if self.test_mode == 'test1':
            self.job_queue = [
                ('wait_for', 'tape', TAPE_SETTLE_SEC),
                ('wait_for', 'cup_1', CUP_SETTLE_SEC),
                ('move_to_start',),
            ]
        elif self.test_mode == 'test2':
            self.job_queue = [
                ('wait_for', 'tape', TAPE_SETTLE_SEC),
                ('wait_for', 'cup_1', CUP_SETTLE_SEC),
                ('wait_for', 'cup_2', CUP_SETTLE_SEC),
                ('move_to_start',),
            ]
        elif self.test_mode == 'test3':
            self.job_queue = [
                ('wait_for', 'tape', TAPE_SETTLE_SEC),
                ('wait_for', 'cup_1', CUP_SETTLE_SEC),
                ('wait_for', 'cup_2', CUP_SETTLE_SEC),
                ('add_base_cup_obstacles',),
                ('wait_for', 'cup_3', CUP_SETTLE_SEC),
                ('move_to_start',),
            ]
        else:
            self.job_queue = [
                ('wait_for', 'tape', TAPE_SETTLE_SEC),
                ('wait_for', 'cup_1', CUP_SETTLE_SEC),
                ('move_to_start',),
                ('wait_for', 'cup_2', CUP_SETTLE_SEC),
                ('add_base_cup_obstacles',),
                ('move_to_start',),
                ('wait_for', 'cup_3', CUP_SETTLE_SEC),
                ('move_to_start',),
            ]
        self.get_logger().info(
            f'Initialized test_mode="{self.test_mode}" '
            f'(vel_scale={self.velocity_scale:.2f}, acc_scale={self.acceleration_scale:.2f}).'
        )

    def _tag_to_cup_geometry(self, tag_pose: PointStamped):
        cx = tag_pose.point.x + self.offset_x
        cy = tag_pose.point.y + self.offset_y
        cup_top_z = tag_pose.point.z
        cup_bottom_z = cup_top_z - self.cup_height
        cup_center_z = cup_top_z - (self.cup_height / 2.0)
        return cx, cy, cup_center_z, cup_top_z, cup_bottom_z

    def _compute_place_target(self, cup_id: int, tape_pose: PointStamped):
        tape_x = tape_pose.point.x + self.offset_x
        tape_y = tape_pose.point.y + self.offset_y
        table_z = tape_pose.point.z
        step_x = self.cup_diameter + self.cup_gap

        if cup_id == 1:
            px, py = tape_x, tape_y
            support_top_z = table_z
            self.cup_1_placed_pos = (px, py, table_z)
        elif cup_id == 2:
            base_x, base_y, base_z = (
                self.cup_1_placed_pos
                if self.cup_1_placed_pos is not None
                else self._tag_to_cup_geometry(self.latest_cup_poses[1])[:2] + (table_z,)
            )
            px = base_x + (self.right_sign_x * step_x)
            py = base_y
            support_top_z = base_z
            self.cup_2_placed_pos = (px, py, base_z)
        elif cup_id == 3:
            if self.cup_1_placed_pos is not None and self.cup_2_placed_pos is not None:
                px = 0.5 * (self.cup_1_placed_pos[0] + self.cup_2_placed_pos[0])
                py = 0.5 * (self.cup_1_placed_pos[1] + self.cup_2_placed_pos[1])
                base_z = max(self.cup_1_placed_pos[2], self.cup_2_placed_pos[2])
            elif self.latest_cup_poses[1] is not None and self.latest_cup_poses[2] is not None:
                c1 = self._tag_to_cup_geometry(self.latest_cup_poses[1])
                c2 = self._tag_to_cup_geometry(self.latest_cup_poses[2])
                px = 0.5 * (c1[0] + c2[0])
                py = 0.5 * (c1[1] + c2[1])
                base_z = table_z
            else:
                px, py = tape_x, tape_y
                base_z = table_z
            support_top_z = base_z + self.cup_height
        else:
            raise ValueError(f'Invalid cup_id: {cup_id}')

        return px, py, support_top_z

    def _enqueue_pick_and_place(self, cup_id: int, tag_pose: PointStamped):
        if self.joint_state is None or self.tape_pose is None:
            self.get_logger().error('Missing joint_state or tape_pose')
            return

        release_offset = float(self.get_parameter('place_release_offset').value)
        cx, cy, cup_center_z, cup_top_z, cup_bottom_z = self._tag_to_cup_geometry(tag_pose)

        pre_grasp_tip_z = cup_top_z + PRE_GRASP_CLEARANCE
        pre_grasp_joints = self.ik_planner.compute_ik(
            self.joint_state, cx, cy, pre_grasp_tip_z + self.gripper_length
        )
        if pre_grasp_joints is None:
            self.get_logger().error(f'IK failed for Cup {cup_id} pre-grasp')
            return

        grasp_tip_z = max(cup_center_z, cup_bottom_z + TABLE_CLEARANCE)
        self.grasp_height = max(grasp_tip_z - cup_bottom_z, TABLE_CLEARANCE)
        grasp_joints = self.ik_planner.compute_ik(
            self.joint_state, cx, cy, grasp_tip_z + self.gripper_length
        )
        if grasp_joints is None:
            self.get_logger().error(f'IK failed for Cup {cup_id} grasp')
            return

        px, py, support_top_z = self._compute_place_target(cup_id, self.tape_pose)
        place_lower_tip_z = support_top_z + self.grasp_height + release_offset
        place_high_tip_z = place_lower_tip_z + 0.12

        place_high_joints = self.ik_planner.compute_ik(
            self.joint_state, px, py, place_high_tip_z + self.gripper_length
        )
        place_lower_joints = self.ik_planner.compute_ik(
            self.joint_state, px, py, place_lower_tip_z + self.gripper_length
        )
        if place_high_joints is None or place_lower_joints is None:
            self.get_logger().error(f'IK failed for Cup {cup_id} place target')
            return

        steps = [
            pre_grasp_joints,
            grasp_joints,
            'toggle_grip',
            pre_grasp_joints,
            place_high_joints,
            place_lower_joints,
            'toggle_grip',
            place_high_joints,
        ]
        self.job_queue = steps + self.job_queue

    def _add_base_cup_obstacles(self):
        if self.cup_1_placed_pos is None or self.cup_2_placed_pos is None:
            return
        if not self.scene_cli.service_is_ready():
            self.get_logger().warn('/apply_planning_scene not available')
            return

        scene = PlanningScene(is_diff=True)
        for obj_id, (bx, by, bz) in [
            ('placed_cup_1', self.cup_1_placed_pos),
            ('placed_cup_2', self.cup_2_placed_pos),
        ]:
            co = CollisionObject()
            co.id = obj_id
            co.header.frame_id = 'base_link'
            co.operation = CollisionObject.ADD
            prim = SolidPrimitive(
                type=SolidPrimitive.BOX,
                dimensions=[self.cup_diameter * 0.95, self.cup_diameter * 0.95, self.cup_height],
            )
            pose = Pose()
            pose.position.x = float(bx)
            pose.position.y = float(by)
            pose.position.z = float(bz + self.cup_height / 2.0)
            pose.orientation.w = 1.0
            co.primitives.append(prim)
            co.primitive_poses.append(pose)
            scene.world.collision_objects.append(co)

        fut = self.scene_cli.call_async(ApplyPlanningScene.Request(scene=scene))
        rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)
        self.get_logger().info('Added placed base cups to planning scene.')

    def _plan_slow_trajectory(self, target_joints: JointState):
        raw_traj = self.ik_planner.plan_to_joints(target_joints)
        if raw_traj is None:
            return None
        slow_jt = _scale_joint_trajectory(raw_traj.joint_trajectory, self.velocity_scale)
        return slow_jt

    def execute_jobs(self):
        if self._busy or self.waiting_for is not None:
            return

        if not self.job_queue:
            self.get_logger().info(f'Test mode "{self.test_mode}" finished!')
            rclpy.shutdown()
            return

        next_job = self.job_queue.pop(0)

        if isinstance(next_job, JointState):
            slow_jt = self._plan_slow_trajectory(next_job)
            if slow_jt is None:
                self.get_logger().error('Trajectory planning failed.')
                return
            self._busy = True
            self._execute_joint_trajectory(slow_jt)

        elif next_job == 'toggle_grip':
            self._busy = True
            self._toggle_gripper()

        elif isinstance(next_job, tuple) and next_job[0] == 'wait_for':
            _, target_name, settle_sec = next_job
            self.waiting_for = target_name
            self.wait_until_time = self.get_clock().now() + Duration(seconds=settle_sec)
            self.get_logger().info(f'Waiting for fresh {target_name}...')

        elif isinstance(next_job, tuple) and next_job[0] == 'move_to_start':
            if self.start_joints is None:
                self.execute_jobs()
                return
            slow_jt = self._plan_slow_trajectory(self.start_joints)
            if slow_jt is None:
                self.get_logger().error('Failed planning back to start_joints.')
                return
            self._busy = True
            self._execute_joint_trajectory(slow_jt)

        elif isinstance(next_job, tuple) and next_job[0] == 'add_base_cup_obstacles':
            self._add_base_cup_obstacles()
            self.execute_jobs()

    def _watchdog_timer(self):
        if self.waiting_for and self.wait_until_time:
            if self.get_clock().now() - self.wait_until_time > Duration(seconds=4.0):
                self.get_logger().warn(f'Still waiting on {self.waiting_for}...')

    def _switch_to_trajectory_controller(self):
        if not self.switch_cli.wait_for_service(timeout_sec=5.0):
            return
        req = SwitchController.Request()
        req.activate_controllers = ['scaled_joint_trajectory_controller']
        req.deactivate_controllers = [
            'freedrive_mode_controller',
            'forward_position_controller',
            'forward_velocity_controller',
        ]
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        fut = self.switch_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)

    def _toggle_gripper(self):
        if not self.gripper_cli.wait_for_service(timeout_sec=5.0):
            self.get_logger().error('/toggle_gripper unavailable')
            self._busy = False
            rclpy.shutdown()
            return
        fut = self.gripper_cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, fut, timeout_sec=2.0)
        self.get_logger().info('Toggled gripper.')
        self._busy = False
        self.execute_jobs()

    def _execute_joint_trajectory(self, joint_traj):
        self.exec_ac.wait_for_server()
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = joint_traj
        send_future = self.exec_ac.send_goal_async(goal)
        send_future.add_done_callback(self._on_goal_sent)

    def _on_goal_sent(self, future):
        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error('Trajectory goal rejected.')
            self._busy = False
            rclpy.shutdown()
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_exec_done)

    def _on_exec_done(self, future):
        try:
            _ = future.result().result
            self.get_logger().info('Segment finished.')
        except Exception as exc:
            self.get_logger().error(f'Execution error: {exc}')
        finally:
            self._busy = False
        self.execute_jobs()


def main(args=None):
    rclpy.init(args=args)
    node = PyramidTestRunner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

# import copy
# from builtin_interfaces.msg import Duration as MsgDuration
# from control_msgs.action import FollowJointTrajectory
# from controller_manager_msgs.srv import SwitchController
# from geometry_msgs.msg import PointStamped, Pose, PoseStamped
# from moveit_msgs.msg import CollisionObject, Constraints, JointConstraint, PlanningScene
# from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetPositionIK
# import rclpy
# from rclpy.action import ActionClient
# from rclpy.duration import Duration
# from rclpy.node import Node
# from rclpy.time import Time
# from sensor_msgs.msg import JointState
# from shape_msgs.msg import SolidPrimitive
# from std_srvs.srv import Trigger

# try:
#     from planning.ik import IKPlanner as _ExternalIKPlanner
# except ImportError:
#     _ExternalIKPlanner = None


# class _FallbackIKPlanner:
#     def __init__(self, node: Node):
#         self.node = node
#         self.ik_client = node.create_client(GetPositionIK, '/compute_ik')
#         self.plan_client = node.create_client(GetMotionPlan, '/plan_kinematic_path')

#     def compute_ik(
#         self,
#         current_joint_state: JointState,
#         x: float,
#         y: float,
#         z: float,
#         qx: float = 0.0,
#         qy: float = 1.0,
#         qz: float = 0.0,
#         qw: float = 0.0,
#     ):
#         if not self.ik_client.wait_for_service(timeout_sec=3.0):
#             return None
#         pose = PoseStamped()
#         pose.header.frame_id = 'base_link'
#         pose.pose.position.x = float(x)
#         pose.pose.position.y = float(y)
#         pose.pose.position.z = float(z)
#         pose.pose.orientation.x = float(qx)
#         pose.pose.orientation.y = float(qy)
#         pose.pose.orientation.z = float(qz)
#         pose.pose.orientation.w = float(qw)

#         req = GetPositionIK.Request()
#         req.ik_request.group_name = 'ur_manipulator'
#         req.ik_request.ik_link_name = 'tool0'
#         req.ik_request.avoid_collisions = True
#         req.ik_request.timeout = MsgDuration(sec=5)
#         req.ik_request.robot_state.joint_state = current_joint_state
#         req.ik_request.pose_stamped = pose

#         fut = self.ik_client.call_async(req)
#         rclpy.spin_until_future_complete(self.node, fut, timeout_sec=6.0)
#         res = fut.result()
#         if res is None or res.error_code.val != res.error_code.SUCCESS:
#             return None
#         return res.solution.joint_state

#     def plan_to_joints(self, target_joint_state: JointState):
#         if not self.plan_client.wait_for_service(timeout_sec=3.0):
#             return None
#         req = GetMotionPlan.Request()
#         req.motion_plan_request.group_name = 'ur_manipulator'
#         req.motion_plan_request.allowed_planning_time = 5.0
#         req.motion_plan_request.planner_id = 'RRTConnectkConfigDefault'

#         constraints = Constraints()
#         for name, pos in zip(target_joint_state.name, target_joint_state.position):
#             constraints.joint_constraints.append(
#                 JointConstraint(
#                     joint_name=name,
#                     position=float(pos),
#                     tolerance_above=0.01,
#                     tolerance_below=0.01,
#                     weight=1.0,
#                 )
#             )
#         req.motion_plan_request.goal_constraints.append(constraints)

#         fut = self.plan_client.call_async(req)
#         rclpy.spin_until_future_complete(self.node, fut, timeout_sec=6.0)
#         res = fut.result()
#         if res is None or res.motion_plan_response.error_code.val != 1:
#             return None
#         return res.motion_plan_response.trajectory


# TAPE_SETTLE_SEC = 1.0
# CUP_SETTLE_SEC = 1.0

# # Physical dimensions (meters) — measure and update for your setup
# GRIPPER_LENGTH = 0.14        # wrist_3_link to fingertips along tool axis
# CUP_HEIGHT = 0.10            # cup height from bottom rim to top ArUco tag
# CUP_DIAMETER = 0.075         # outer diameter of cup
# CUP_GAP = 0.015              # spacing between left and right base cups
# PRE_GRASP_CLEARANCE = 0.05   # clearance above top of cup before descending
# TABLE_CLEARANCE = 0.01       # minimum clearance above support surface

# # Calibration / coordinate offsets (verify on hardware)
# OFFSET_X = 0.01
# OFFSET_Y = 0.125


# class PyramidCupStacker(Node):
#     def __init__(self):
#         super().__init__('pyramid_cup_stacker')

#         self.cup_height = float(self.declare_parameter('cup_height', CUP_HEIGHT).value)
#         self.cup_diameter = float(self.declare_parameter('cup_diameter', CUP_DIAMETER).value)
#         self.cup_gap = float(self.declare_parameter('cup_gap', CUP_GAP).value)
#         self.gripper_length = float(self.declare_parameter('gripper_length', GRIPPER_LENGTH).value)
#         self.offset_x = float(self.declare_parameter('offset_x', OFFSET_X).value)
#         self.offset_y = float(self.declare_parameter('offset_y', OFFSET_Y).value)

#         self.cup_1_sub = self.create_subscription(PointStamped, '/cup_1_pose', self._on_cup_1, 1)
#         self.cup_2_sub = self.create_subscription(PointStamped, '/cup_2_pose', self._on_cup_2, 1)
#         self.cup_3_sub = self.create_subscription(PointStamped, '/cup_3_pose', self._on_cup_3, 1)
#         self.tape_sub = self.create_subscription(PointStamped, '/tape_pose', self._on_tape, 1)
#         self.joint_state_sub = self.create_subscription(JointState, '/joint_states', self._on_joint_state, 1)

#         self.exec_ac = ActionClient(
#             self,
#             FollowJointTrajectory,
#             '/scaled_joint_trajectory_controller/follow_joint_trajectory',
#         )
#         self.gripper_cli = self.create_client(Trigger, '/toggle_gripper')
#         self.switch_cli = self.create_client(SwitchController, '/controller_manager/switch_controller')
#         self.scene_cli = self.create_client(ApplyPlanningScene, '/apply_planning_scene')

#         self.ik_planner = _ExternalIKPlanner() if _ExternalIKPlanner is not None else _FallbackIKPlanner(self)

#         self.joint_state = None
#         self.start_joints = None
#         self.tape_pose = None
#         self.grasp_height = None
#         self.left_leg_pos = None
#         self.right_leg_pos = None

#         self.waiting_for = None
#         self.wait_until_time = None
#         self.job_queue = []
#         self._busy = False

#         self.create_timer(3.0, self._watchdog_timer)
#         self._switch_to_trajectory_controller()
#         self._begin_pyramid_sequence()

#     def _on_joint_state(self, msg: JointState):
#         self.joint_state = msg
#         if self.start_joints is None:
#             self.start_joints = copy.deepcopy(msg)
#             self.get_logger().info('Recorded start_joints observation pose.')

#     def _on_tape(self, msg: PointStamped):
#         if self.waiting_for != 'tape':
#             return
#         if self.wait_until_time and Time.from_msg(msg.header.stamp) < self.wait_until_time:
#             return
#         self.waiting_for = None
#         self.tape_pose = msg
#         self.get_logger().info(
#             f'Fresh /tape_pose at ({msg.point.x:.3f}, {msg.point.y:.3f}, {msg.point.z:.3f})'
#         )
#         self.execute_jobs()

#     def _on_cup_1(self, msg: PointStamped):
#         self._handle_cup_detection(1, msg)

#     def _on_cup_2(self, msg: PointStamped):
#         self._handle_cup_detection(2, msg)

#     def _on_cup_3(self, msg: PointStamped):
#         self._handle_cup_detection(3, msg)

#     def _handle_cup_detection(self, cup_id: int, msg: PointStamped):
#         expected = f'cup_{cup_id}'
#         if self.waiting_for != expected:
#             return
#         if self.wait_until_time and Time.from_msg(msg.header.stamp) < self.wait_until_time:
#             return
#         self.waiting_for = None
#         self.get_logger().info(
#             f'Detected Cup {cup_id} tag at ({msg.point.x:.3f}, {msg.point.y:.3f}, {msg.point.z:.3f})'
#         )
#         self._enqueue_pick_and_place_for_cup(cup_id, msg)
#         self.execute_jobs()

#     def _begin_pyramid_sequence(self):
#         self.job_queue.append(('wait_for', 'tape', TAPE_SETTLE_SEC))
#         self.job_queue.append(('wait_for', 'cup_1', CUP_SETTLE_SEC))
#         self.job_queue.append(('move_to_start',))
#         self.job_queue.append(('wait_for', 'cup_2', CUP_SETTLE_SEC))
#         self.job_queue.append(('add_base_cup_obstacles',))
#         self.job_queue.append(('move_to_start',))
#         self.job_queue.append(('wait_for', 'cup_3', CUP_SETTLE_SEC))
#         self.job_queue.append(('move_to_start',))
#         self.execute_jobs()

#     def _tag_to_cup_geometry(self, tag_pose: PointStamped):
#         cx = tag_pose.point.x + self.offset_x
#         cy = tag_pose.point.y + self.offset_y
#         cup_top_z = tag_pose.point.z
#         cup_bottom_z = cup_top_z - self.cup_height
#         cup_center_z = cup_top_z - (self.cup_height / 2.0)
#         return cx, cy, cup_center_z, cup_top_z, cup_bottom_z

#     def _compute_place_target(self, cup_id: int, tape_pose: PointStamped):
#         tape_x = tape_pose.point.x + self.offset_x
#         tape_y = tape_pose.point.y + self.offset_y
#         table_z = tape_pose.point.z
#         step_x = (self.cup_diameter / 2.0) + (self.cup_gap / 2.0)

#         if cup_id == 1:
#             px = tape_x - step_x
#             py = tape_y
#             support_top_z = table_z
#             self.left_leg_pos = (px, py, table_z)
#         elif cup_id == 2:
#             px = tape_x + step_x
#             py = tape_y
#             support_top_z = table_z
#             self.right_leg_pos = (px, py, table_z)
#         elif cup_id == 3:
#             if self.left_leg_pos is not None and self.right_leg_pos is not None:
#                 px = 0.5 * (self.left_leg_pos[0] + self.right_leg_pos[0])
#                 py = 0.5 * (self.left_leg_pos[1] + self.right_leg_pos[1])
#             else:
#                 px = tape_x
#                 py = tape_y
#             support_top_z = table_z + self.cup_height
#         else:
#             raise ValueError(f'Unsupported cup_id: {cup_id}')

#         return px, py, support_top_z

#     def _enqueue_pick_and_place_for_cup(self, cup_id: int, tag_pose: PointStamped):
#         if self.joint_state is None or self.tape_pose is None:
#             self.get_logger().error('Missing joint_state or tape_pose when planning cup')
#             return

#         cx, cy, cup_center_z, cup_top_z, cup_bottom_z = self._tag_to_cup_geometry(tag_pose)

#         pre_grasp_tip_z = cup_top_z + PRE_GRASP_CLEARANCE
#         pre_grasp_wrist_z = pre_grasp_tip_z + self.gripper_length
#         pre_grasp_joints = self.ik_planner.compute_ik(self.joint_state, cx, cy, pre_grasp_wrist_z)
#         if pre_grasp_joints is None:
#             self.get_logger().error(f'IK failed for Cup {cup_id} pre-grasp')
#             return

#         grasp_tip_z = max(cup_center_z, cup_bottom_z + TABLE_CLEARANCE)
#         self.grasp_height = max(grasp_tip_z - cup_bottom_z, TABLE_CLEARANCE)
#         grasp_wrist_z = grasp_tip_z + self.gripper_length
#         grasp_joints = self.ik_planner.compute_ik(self.joint_state, cx, cy, grasp_wrist_z)
#         if grasp_joints is None:
#             self.get_logger().error(f'IK failed for Cup {cup_id} grasp')
#             return

#         px, py, support_top_z = self._compute_place_target(cup_id, self.tape_pose)
#         place_lower_tip_z = support_top_z + TABLE_CLEARANCE + self.grasp_height + 0.015
#         place_high_tip_z = place_lower_tip_z + 0.10

#         place_high_joints = self.ik_planner.compute_ik(
#             self.joint_state, px, py, place_high_tip_z + self.gripper_length
#         )
#         place_lower_joints = self.ik_planner.compute_ik(
#             self.joint_state, px, py, place_lower_tip_z + self.gripper_length
#         )
#         if place_high_joints is None or place_lower_joints is None:
#             self.get_logger().error(f'IK failed for Cup {cup_id} place pose')
#             return

#         pick_and_place_steps = [
#             pre_grasp_joints,
#             grasp_joints,
#             'toggle_grip',
#             pre_grasp_joints,
#             place_high_joints,
#             place_lower_joints,
#             'toggle_grip',
#             place_high_joints,
#         ]
#         self.job_queue = pick_and_place_steps + self.job_queue

#     def _add_base_cup_obstacles_to_scene(self):
#         if self.left_leg_pos is None or self.right_leg_pos is None:
#             return
#         if not self.scene_cli.service_is_ready():
#             self.get_logger().warn('/apply_planning_scene unavailable; skipping base-cup obstacles')
#             return

#         scene = PlanningScene(is_diff=True)
#         for obj_id, (bx, by, bz) in [('placed_cup_1', self.left_leg_pos), ('placed_cup_2', self.right_leg_pos)]:
#             co = CollisionObject()
#             co.id = obj_id
#             co.header.frame_id = 'base_link'
#             co.operation = CollisionObject.ADD
#             prim = SolidPrimitive(
#                 type=SolidPrimitive.BOX,
#                 dimensions=[self.cup_diameter * 0.95, self.cup_diameter * 0.95, self.cup_height],
#             )
#             pose = Pose()
#             pose.position.x = float(bx)
#             pose.position.y = float(by)
#             pose.position.z = float(bz + self.cup_height / 2.0)
#             pose.orientation.w = 1.0
#             co.primitives.append(prim)
#             co.primitive_poses.append(pose)
#             scene.world.collision_objects.append(co)

#         future = self.scene_cli.call_async(ApplyPlanningScene.Request(scene=scene))
#         rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
#         self.get_logger().info('Added placed base cups (1 & 2) to MoveIt planning scene.')

#     def execute_jobs(self):
#         if self._busy or self.waiting_for is not None:
#             return

#         if not self.job_queue:
#             self.get_logger().info('3-cup pyramid sequence completed!')
#             rclpy.shutdown()
#             return

#         next_job = self.job_queue.pop(0)

#         if isinstance(next_job, JointState):
#             traj = self.ik_planner.plan_to_joints(next_job)
#             if traj is None:
#                 self.get_logger().error('Failed to plan trajectory to target joints.')
#                 return
#             self._busy = True
#             self._execute_joint_trajectory(traj.joint_trajectory)

#         elif next_job == 'toggle_grip':
#             self._busy = True
#             self._toggle_gripper()

#         elif isinstance(next_job, tuple) and next_job[0] == 'wait_for':
#             _, target_name, settle_sec = next_job
#             self.waiting_for = target_name
#             self.wait_until_time = self.get_clock().now() + Duration(seconds=settle_sec)
#             self.get_logger().info(f'Waiting for fresh {target_name} detection...')

#         elif isinstance(next_job, tuple) and next_job[0] == 'move_to_start':
#             if self.start_joints is None:
#                 self.get_logger().warn('start_joints not recorded yet')
#                 self.execute_jobs()
#                 return
#             traj = self.ik_planner.plan_to_joints(self.start_joints)
#             if traj is None:
#                 self.get_logger().error('Failed to plan trajectory back to start_joints.')
#                 return
#             self._busy = True
#             self._execute_joint_trajectory(traj.joint_trajectory)

#         elif isinstance(next_job, tuple) and next_job[0] == 'add_base_cup_obstacles':
#             self._add_base_cup_obstacles_to_scene()
#             self.execute_jobs()

#         else:
#             self.get_logger().warn(f'Unknown job entry: {next_job}')
#             self.execute_jobs()

#     def _watchdog_timer(self):
#         if self.waiting_for and self.wait_until_time:
#             if self.get_clock().now() - self.wait_until_time > Duration(seconds=4.0):
#                 self.get_logger().warn(
#                     f'Still waiting on {self.waiting_for}. Check camera view, ArUco IDs, and /tape_pose.'
#                 )

#     def _switch_to_trajectory_controller(self):
#         if not self.switch_cli.wait_for_service(timeout_sec=5.0):
#             return
#         req = SwitchController.Request()
#         req.activate_controllers = ['scaled_joint_trajectory_controller']
#         req.deactivate_controllers = [
#             'freedrive_mode_controller',
#             'forward_position_controller',
#             'forward_velocity_controller',
#         ]
#         req.strictness = SwitchController.Request.BEST_EFFORT
#         req.activate_asap = True
#         future = self.switch_cli.call_async(req)
#         rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)

#     def _toggle_gripper(self):
#         if not self.gripper_cli.wait_for_service(timeout_sec=5.0):
#             self.get_logger().error('/toggle_gripper service not available')
#             self._busy = False
#             rclpy.shutdown()
#             return
#         future = self.gripper_cli.call_async(Trigger.Request())
#         rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
#         self.get_logger().info('Gripper toggled.')
#         self._busy = False
#         self.execute_jobs()

#     def _execute_joint_trajectory(self, joint_traj):
#         self.exec_ac.wait_for_server()
#         goal = FollowJointTrajectory.Goal()
#         goal.trajectory = joint_traj
#         send_future = self.exec_ac.send_goal_async(goal)
#         send_future.add_done_callback(self._on_goal_sent)

#     def _on_goal_sent(self, future):
#         goal_handle = future.result()
#         if goal_handle is None or not goal_handle.accepted:
#             self.get_logger().error('Trajectory goal rejected.')
#             self._busy = False
#             rclpy.shutdown()
#             return
#         result_future = goal_handle.get_result_async()
#         result_future.add_done_callback(self._on_exec_done)

#     def _on_exec_done(self, future):
#         try:
#             _ = future.result().result
#             self.get_logger().info('Trajectory segment complete.')
#         except Exception as exc:
#             self.get_logger().error(f'Trajectory execution error: {exc}')
#         finally:
#             self._busy = False
#         self.execute_jobs()


# def main(args=None):
#     rclpy.init(args=args)
#     node = PyramidCupStacker()
#     try:
#         rclpy.spin(node)
#     except KeyboardInterrupt:
#         pass
#     finally:
#         node.destroy_node()
#         rclpy.shutdown()


# if __name__ == '__main__':
#     main()