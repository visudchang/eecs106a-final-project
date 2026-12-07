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

    def _call_async(self, client, request, service_name, timeout_sec, callback):
        if not client.service_is_ready():
            self.node.get_logger().error(f'{service_name} is unavailable')
            callback(None)
            return

        future = client.call_async(request)
        completed = False
        timeout_timer = None

        def finish(result):
            nonlocal completed
            if completed:
                return
            completed = True
            if timeout_timer is not None:
                timeout_timer.cancel()
                self.node.destroy_timer(timeout_timer)
            callback(result)

        def on_timeout():
            self.node.get_logger().error(
                f'{service_name} did not respond within {timeout_sec:.1f} seconds'
            )
            future.cancel()
            finish(None)

        def on_done(done_future):
            try:
                finish(done_future.result())
            except Exception as exc:
                self.node.get_logger().error(f'{service_name} request failed: {exc}')
                finish(None)

        timeout_timer = self.node.create_timer(timeout_sec, on_timeout)
        future.add_done_callback(on_done)

    def compute_ik_async(
        self,
        current_joint_state: JointState,
        x: float,
        y: float,
        z: float,
        callback,
        qx: float = 0.0,
        qy: float = 1.0,
        qz: float = 0.0,
        qw: float = 0.0,
    ):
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

        def on_response(response):
            if response is None:
                callback(None)
            elif response.error_code.val != response.error_code.SUCCESS:
                self.node.get_logger().error(
                    f'/compute_ik rejected target ({x:.3f}, {y:.3f}, {z:.3f}) '
                    f'with MoveIt error {response.error_code.val}'
                )
                callback(None)
            else:
                callback(response.solution.joint_state)

        self._call_async(self.ik_client, req, '/compute_ik', 6.0, on_response)

    def plan_to_joints_async(self, target_joint_state: JointState, callback):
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

        def on_response(response):
            if response is None:
                callback(None)
                return
            result = response.motion_plan_response
            if result.error_code.val != result.error_code.SUCCESS:
                self.node.get_logger().error(
                    f'/plan_kinematic_path failed with MoveIt error '
                    f'{result.error_code.val}'
                )
                callback(None)
                return
            callback(result.trajectory)

        self._call_async(
            self.plan_client, req, '/plan_kinematic_path', 7.0, on_response
        )


TAPE_SETTLE_SEC = 1.0
CUP_SETTLE_SEC = 1.0

# Physical dimensions (meters) — 16 oz cup: 117 mm tall, 92 mm top rim diameter (57 mm bottom)
GRIPPER_LENGTH = 0.14        # wrist_3_link to fingertips (kept from Lab 5)
CUP_HEIGHT = 0.117           # height of cup (4 5/8" = 117 mm = 0.117 m)
CUP_DIAMETER = 0.092         # outer top rim diameter of cup (3 5/8" = 92 mm = 0.092 m)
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

        self.ik_planner = _FallbackIKPlanner(
            self, self.velocity_scale, self.acceleration_scale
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
            elif p.name == 'cup_height' and p.type_ in (
                Parameter.Type.DOUBLE,
                Parameter.Type.INTEGER,
            ):
                self.cup_height = float(p.value)
                self.get_logger().info(f'Updated cup_height to {self.cup_height:.4f} m')
            elif p.name == 'cup_diameter' and p.type_ in (
                Parameter.Type.DOUBLE,
                Parameter.Type.INTEGER,
            ):
                self.cup_diameter = float(p.value)
                self.get_logger().info(f'Updated cup_diameter to {self.cup_diameter:.4f} m')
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
        self._busy = True

        def fail(stage):
            self.get_logger().error(f'IK failed for Cup {cup_id} {stage}')
            self._busy = False
            self.execute_jobs()

        pre_grasp_tip_z = cup_top_z + PRE_GRASP_CLEARANCE

        def on_pre_grasp(pre_grasp_joints):
            if pre_grasp_joints is None:
                fail('pre-grasp')
                return

            grasp_tip_z = max(cup_center_z, cup_bottom_z + TABLE_CLEARANCE)
            self.grasp_height = max(grasp_tip_z - cup_bottom_z, TABLE_CLEARANCE)

            def on_grasp(grasp_joints):
                if grasp_joints is None:
                    fail('grasp')
                    return

                px, py, support_top_z = self._compute_place_target(cup_id, self.tape_pose)
                place_lower_tip_z = support_top_z + self.grasp_height + release_offset
                place_high_tip_z = place_lower_tip_z + 0.12

                def on_place_high(place_high_joints):
                    if place_high_joints is None:
                        fail('place target')
                        return

                    def on_place_lower(place_lower_joints):
                        if place_lower_joints is None:
                            fail('place target')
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
                        self._busy = False
                        self.execute_jobs()

                    self.ik_planner.compute_ik_async(
                        self.joint_state,
                        px,
                        py,
                        place_lower_tip_z + self.gripper_length,
                        on_place_lower,
                    )

                self.ik_planner.compute_ik_async(
                    self.joint_state,
                    px,
                    py,
                    place_high_tip_z + self.gripper_length,
                    on_place_high,
                )

            self.ik_planner.compute_ik_async(
                self.joint_state,
                cx,
                cy,
                grasp_tip_z + self.gripper_length,
                on_grasp,
            )

        self.ik_planner.compute_ik_async(
            self.joint_state,
            cx,
            cy,
            pre_grasp_tip_z + self.gripper_length,
            on_pre_grasp,
        )

    def _add_base_cup_obstacles(self):
        if self.cup_1_placed_pos is None or self.cup_2_placed_pos is None:
            self._busy = False
            self.execute_jobs()
            return
        if not self.scene_cli.service_is_ready():
            self.get_logger().warn('/apply_planning_scene not available')
            self._busy = False
            self.execute_jobs()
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
        fut.add_done_callback(self._on_obstacles_added)

    def _on_obstacles_added(self, future):
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().error(f'Failed to update planning scene: {exc}')
        else:
            if response is None or not response.success:
                self.get_logger().error('MoveIt rejected the planning-scene update.')
            else:
                self.get_logger().info('Added placed base cups to planning scene.')
        self._busy = False
        self.execute_jobs()

    def _plan_slow_trajectory_async(self, target_joints: JointState, callback):
        def on_plan(raw_trajectory):
            if raw_trajectory is None:
                callback(None)
                return
            callback(
                _scale_joint_trajectory(
                    raw_trajectory.joint_trajectory, self.velocity_scale
                )
            )

        self.ik_planner.plan_to_joints_async(target_joints, on_plan)

    def _on_trajectory_planned(self, joint_trajectory, failure_message):
        if joint_trajectory is None:
            self.get_logger().error(failure_message)
            self._busy = False
            return
        self._execute_joint_trajectory(joint_trajectory)

    def execute_jobs(self):
        if self._busy or self.waiting_for is not None:
            return

        if not self.job_queue:
            self.get_logger().info(f'Test mode "{self.test_mode}" finished!')
            if rclpy.ok():
                rclpy.shutdown()
            return

        next_job = self.job_queue.pop(0)

        if isinstance(next_job, JointState):
            self._busy = True
            self._plan_slow_trajectory_async(
                next_job,
                lambda trajectory: self._on_trajectory_planned(
                    trajectory, 'Trajectory planning failed.'
                ),
            )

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
            self._busy = True
            self._plan_slow_trajectory_async(
                self.start_joints,
                lambda trajectory: self._on_trajectory_planned(
                    trajectory, 'Failed planning back to start_joints.'
                ),
            )

        elif isinstance(next_job, tuple) and next_job[0] == 'add_base_cup_obstacles':
            self._busy = True
            self._add_base_cup_obstacles()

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
        if not self.gripper_cli.service_is_ready():
            self.get_logger().error('/toggle_gripper unavailable')
            self._busy = False
            return
        fut = self.gripper_cli.call_async(Trigger.Request())
        fut.add_done_callback(self._on_gripper_toggled)

    def _on_gripper_toggled(self, future):
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().error(f'/toggle_gripper request failed: {exc}')
            self._busy = False
            return
        if response is None or not response.success:
            self.get_logger().error('/toggle_gripper did not report success')
            self._busy = False
            return
        self.get_logger().info(f'Gripper toggled: {response.message}')
        self._busy = False
        self.execute_jobs()

    def _execute_joint_trajectory(self, joint_traj):
        if not self.exec_ac.server_is_ready():
            self.get_logger().error('Trajectory action server is unavailable.')
            self._busy = False
            return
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
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()