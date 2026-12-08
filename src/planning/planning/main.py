"""Cup-pyramid pick-and-place for the UR7e.

Sequence (test_mode:=all):
  1. Open the gripper and look at the workspace from the start pose.
  2. Measure the blue tape (table height + Cup 1 target) and the ArUco cup tags.
  3. Cup 1 -> base centre on the tape.
     Cup 2 -> one cup width (+ gap) to the "right" of Cup 1, on the table.
     Cup 3 -> centred between Cups 1 and 2, resting on top of them.

Every pick/place uses straight-line (Cartesian) moves:
  * vertical descent / lift above the cup,
  * horizontal carry at a "transit height" where the bottom of the held cup clears
    the tallest cup in the workspace by transit_clearance,
so the gripper and the carried cup never sweep sideways through other cups.
Unpicked and placed cups are also added to the MoveIt planning scene.

Height convention: every height is measured from the table height reported by the
tape (tape z). Cup bottoms are assumed to be on the table (z = table_z) and the tag
is only used for the cup's XY. Using the same table reference for picking and placing
makes any error in that estimate cancel out between pick and place.
"""

import copy
import math
import os
import socket
import statistics

from builtin_interfaces.msg import Duration as MsgDuration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PointStamped, Pose, PoseStamped
from moveit_msgs.msg import CollisionObject, Constraints, JointConstraint, PlanningScene
from moveit_msgs.srv import (
    ApplyPlanningScene,
    GetCartesianPath,
    GetMotionPlan,
    GetPositionIK,
)
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory


# Physical dimensions (meters). Cups stand upside down: the 67 mm opening is on the table
# and the 42 mm closed end is on top, carrying a 1" (25.4 mm) ArUco tag.
GRIPPER_LENGTH = 0.14         # tool0 (flange) to fingertips (kept from Lab 5)
CUP_HEIGHT = 0.068            # height of cup (68 mm)
CUP_DIAMETER = 0.067          # widest diameter of the cup (67 mm opening, on the table)
CUP_TOP_DIAMETER = 0.042      # narrow closed end of the cup (on top, carries the tag)
CUP_GAP = 0.004               # spacing between Cup 1 and Cup 2 at their widest point
GRASP_DEPTH = 0.01            # fingertips stop this far below the top of the cup when gripping
TRANSIT_CLEARANCE = 0.06      # held cup's bottom clears the tallest cup by this much while carried
PLACE_RELEASE_OFFSET = 0.003  # cup bottom this far above its support when the gripper opens
STACK_RELEASE_OFFSET = 0.01   # same, for cups set on top of other cups (don't push down on them)
# Restacking (test_mode:=restack, separate from building): with the pyramid standing, take it
# apart from the top and nest every cup, still upside down, in one vertical column beside Cup 1.
NEST_STEP = 0.008             # how much taller the nested column gets per added cup (measure this)
NEST_RELEASE_OFFSET = 0.02    # held cup is released this far above its fully nested height
RESTACK_DX = -0.10            # column centre from Cup 1, along the row (negative = away from Cup 2)
RESTACK_DY = 0.0              # column centre from Cup 1, along base_link y
# Order to take each pyramid apart (by its number of cups): a cup goes only once nothing
# rests on it.
UNSTACK_ORDER = {
    6: (6, 5, 3, 4, 2, 1),
    10: (10, 9, 6, 8, 5, 3, 7, 4, 2, 1),
}
CUP_OBSTACLE_MARGIN = 0.01    # extra radius on cup collision cylinders in the planning scene
TAG_HEIGHT_TOLERANCE = 0.025  # warn if a tag's z disagrees with table_z + cup_height by more

# Motion scaling (fraction of the robot's max joint velocity / acceleration)
VELOCITY_SCALE = 0.7
ACCELERATION_SCALE = 0.7

# Calibration / frame conventions — verify on your setup
# Added to every ArUco cup position. Measured 2026-12-07 from the tuck pose: jogging the
# fingertips over Cup 1 gave tool0 (0.187, 0.665) vs. detected (0.199, 0.662).
OFFSET_X = -0.006
OFFSET_Y = 0.002   # +0.003 measured, then moved 1 mm in -y after the first test
# Added to the tape position (depth camera, so calibrated separately from the tags).
TAPE_OFFSET_X = 0.0
TAPE_OFFSET_Y = 0.0
RIGHT_SIGN_X = 1.0            # Cup 2 goes on the +X side of Cup 1 (-1.0 = -X side)
GRIPPER_YAW_DEG = 0.0         # rotate the gripper about vertical (fingers' closing direction)

# Perception sampling
OBSERVE_SETTLE_SEC = 0.5      # ignore detections for this long after the arm stops
OBSERVE_WINDOW_SEC = 0.8      # then collect detections for at least this long
OBSERVE_MIN_SAMPLES = 3       # and require at least this many per required target

# Look closer: before picking a cup (and before placing Cup 1 on the tape) the arm moves the
# wrist camera straight above it, at the camera height of the start pose, and measures again.
# Every tag is then seen near the image centre, where OFFSET_X/OFFSET_Y were calibrated.
LOOK_CLOSER = True
CAMERA_FRAME = 'camera_color_optical_frame'
LOOK_GIVE_UP_SEC = 6.0        # keep the start-pose estimate if the tag isn't seen from above
# Cups placed during this run are not re-measured by camera: where the arm released them is
# more accurate than an off-centre tag reading. (Cups placed before the run always are.)
REMEASURE_PLACED = False

GRIPPER_SETTLE_SEC = 0.5      # wait after a gripper command for the fingers to finish moving

# Robotiq gripper, commanded over the same URCap socket ur7e_utils' /toggle_gripper uses.
# /toggle_gripper can only go fully closed (POS 255), which crushes the cup, so by default
# the node commands a position instead: the cup's width at the grip height minus
# GRIP_SQUEEZE on each side.
GRIPPER_PORT = 63352
GRIP_SQUEEZE = 0.002          # each finger goes this far past the cup wall (m)
GRIPPER_MAX_WIDTH = 0.050     # finger gap at POS 0 (Robotiq Hand-E: 50 mm stroke)
GRIPPER_CLOSED_POS = 255      # POS at which the fingertips meet (Hand-E)
GRIPPER_MIN_CLEARANCE = 0.0015  # refuse to grasp if the open fingers clear the cup by less per side
GRIPPER_SPEED = 128           # 0-255
GRIPPER_FORCE = 30            # 0-255; low so the fingers stall on the cup instead of crushing
GRIPPER_CLOSE_POS = 50        # tested by hand 2026-12-07: grips the cup without crushing it
CARTESIAN_MIN_FRACTION = 0.99
CARTESIAN_MAX_STEP = 0.005    # m between Cartesian waypoints
MAX_JOINT_STEP_RAD = 0.35     # reject Cartesian paths with a joint jump larger than this per step

# Structure (base-centre of each cup). The 6-cup pyramid is cups 1-6; the 10-cup (four-high)
# pyramid adds 7-10 on the right_sign_x side:
#   layer 1:  1   2   4   7      ('beside', ref): ref + (cup_diameter + cup_gap) along right_sign_x
#   layer 2:    3   5   8        ('on', a, b):    midpoint of a and b, one cup height up
#   layer 3:      6   9
#   layer 4:        10
CUP_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
LAYOUT = {
    1: ('tape',),
    2: ('beside', 1),
    3: ('on', 1, 2),
    4: ('beside', 2),
    5: ('on', 2, 4),
    6: ('on', 3, 5),
    7: ('beside', 4),
    8: ('on', 4, 7),
    9: ('on', 5, 8),
    10: ('on', 6, 9),
}
# How many cups high each cup's base sits.
LEVEL = {1: 0, 2: 0, 4: 0, 7: 0, 3: 1, 5: 1, 8: 1, 6: 2, 9: 2, 10: 3}
# Position along the row, in cup spacings (cup_diameter + cup_gap) from Cup 1.
ROW_POS = {
    1: 0.0, 2: 1.0, 4: 2.0, 7: 3.0,
    3: 0.5, 5: 1.5, 8: 2.5,
    6: 1.0, 9: 2.0,
    10: 1.5,
}


def _layout_refs(cup):
    """Cups that must already be placed before this cup can be placed."""
    return [r for r in LAYOUT[cup][1:]]


UR_ARM_JOINTS = (
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
)


def _scale_joint_trajectory(traj: JointTrajectory, speed_scale: float) -> JointTrajectory:
    """Slow a time-parameterised JointTrajectory down by speed_scale in (0, 1]."""
    scale = max(0.05, min(1.0, float(speed_scale)))
    if scale >= 0.999:
        return traj

    scaled = copy.deepcopy(traj)
    time_factor = 1.0 / scale
    for pt in scaled.points:
        total_ns = pt.time_from_start.sec * 1_000_000_000 + pt.time_from_start.nanosec
        new_ns = int(round(total_ns * time_factor))
        pt.time_from_start.sec = new_ns // 1_000_000_000
        pt.time_from_start.nanosec = new_ns % 1_000_000_000
        if pt.velocities:
            pt.velocities = [v * scale for v in pt.velocities]
        if pt.accelerations:
            pt.accelerations = [a * scale * scale for a in pt.accelerations]
    return scaled


def _traj_duration_sec(traj: JointTrajectory) -> float:
    if not traj.points:
        return 0.0
    t = traj.points[-1].time_from_start
    return t.sec + t.nanosec * 1e-9


def _retime_if_untimed(traj: JointTrajectory, max_joint_vel: float) -> JointTrajectory:
    """Give a trajectory timestamps if the server returned it without any."""
    if _traj_duration_sec(traj) > 0.0 or len(traj.points) < 2:
        return traj
    timed = copy.deepcopy(traj)
    t = 0.0
    for i, pt in enumerate(timed.points):
        if i > 0:
            prev = timed.points[i - 1].positions
            delta = max((abs(a - b) for a, b in zip(pt.positions, prev)), default=0.0)
            t += max(delta / max_joint_vel, 0.02)
        pt.time_from_start = MsgDuration(sec=int(t), nanosec=int((t % 1.0) * 1e9))
        pt.velocities = []
        pt.accelerations = []
    return timed


def _arm_only(js: JointState) -> JointState:
    """Strip non-arm joints (e.g. gripper) out of a JointState."""
    out = JointState()
    out.header = js.header
    for i, name in enumerate(js.name):
        if any(name.endswith(j) for j in UR_ARM_JOINTS) and i < len(js.position):
            out.name.append(name)
            out.position.append(js.position[i])
    return out


def _tool_down_quaternion(yaw_rad: float):
    """tool0 z-axis pointing straight down, rotated by yaw about base z.

    yaw = 0 gives (qx, qy, qz, qw) = (0, 1, 0, 0), the Lab 5 default.
    """
    half = 0.5 * yaw_rad
    return (-math.sin(half), math.cos(half), 0.0, 0.0)


class MoveItClient:
    """Thin async wrappers around move_group's IK, planning and Cartesian services."""

    def __init__(self, node: Node, vel_scale: float, acc_scale: float):
        self.node = node
        self.vel_scale = vel_scale
        self.acc_scale = acc_scale
        self.ik_client = node.create_client(GetPositionIK, '/compute_ik')
        self.plan_client = node.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.cartesian_client = node.create_client(GetCartesianPath, '/compute_cartesian_path')

    def missing_services(self):
        clients = {
            '/compute_ik': self.ik_client,
            '/plan_kinematic_path': self.plan_client,
            '/compute_cartesian_path': self.cartesian_client,
        }
        return [name for name, cli in clients.items() if not cli.service_is_ready()]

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

    def compute_ik_async(self, seed_state: JointState, pose: Pose, callback):
        stamped = PoseStamped()
        stamped.header.frame_id = 'base_link'
        stamped.pose = pose

        req = GetPositionIK.Request()
        req.ik_request.group_name = 'ur_manipulator'
        req.ik_request.ik_link_name = 'tool0'
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout = MsgDuration(sec=5)
        req.ik_request.robot_state.joint_state = seed_state
        req.ik_request.pose_stamped = stamped

        p = pose.position

        def on_response(response):
            if response is None:
                callback(None)
            elif response.error_code.val != response.error_code.SUCCESS:
                self.node.get_logger().error(
                    f'/compute_ik rejected tool0 target ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) '
                    f'with MoveIt error {response.error_code.val}'
                )
                callback(None)
            else:
                callback(_arm_only(response.solution.joint_state))

        self._call_async(self.ik_client, req, '/compute_ik', 6.0, on_response)

    def plan_to_joints_async(self, target_joint_state: JointState, callback):
        """Collision-aware joint-space plan; MoveIt applies the velocity/acceleration scaling."""
        req = GetMotionPlan.Request()
        req.motion_plan_request.group_name = 'ur_manipulator'
        req.motion_plan_request.num_planning_attempts = 3
        req.motion_plan_request.allowed_planning_time = 5.0
        req.motion_plan_request.planner_id = 'RRTConnectkConfigDefault'
        req.motion_plan_request.max_velocity_scaling_factor = float(self.vel_scale)
        req.motion_plan_request.max_acceleration_scaling_factor = float(self.acc_scale)

        constraints = Constraints()
        arm_target = _arm_only(target_joint_state)
        for name, pos in zip(arm_target.name, arm_target.position):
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
                    f'/plan_kinematic_path failed with MoveIt error {result.error_code.val}'
                )
                callback(None)
                return
            callback(result.trajectory.joint_trajectory)

        self._call_async(self.plan_client, req, '/plan_kinematic_path', 7.0, on_response)

    def cartesian_path_async(self, waypoints, avoid_collisions: bool, callback):
        """Straight-line tool0 path from the current state. callback(joint_traj | None, fraction)."""
        req = GetCartesianPath.Request()
        req.header.frame_id = 'base_link'
        req.start_state.is_diff = True  # start from move_group's current robot state
        req.group_name = 'ur_manipulator'
        req.link_name = 'tool0'
        req.waypoints = list(waypoints)
        req.max_step = CARTESIAN_MAX_STEP
        req.jump_threshold = 0.0  # joint jumps are checked in the node instead
        req.avoid_collisions = bool(avoid_collisions)

        def on_response(response):
            if response is None:
                callback(None, 0.0)
                return
            if response.error_code.val != response.error_code.SUCCESS:
                self.node.get_logger().error(
                    f'/compute_cartesian_path failed with MoveIt error {response.error_code.val}'
                )
                callback(None, float(response.fraction))
                return
            callback(response.solution.joint_trajectory, float(response.fraction))

        self._call_async(
            self.cartesian_client, req, '/compute_cartesian_path', 7.0, on_response
        )


class PyramidTestRunner(Node):
    def __init__(self):
        super().__init__('pyramid_test_runner')

        def dparam(name, default):
            return float(self.declare_parameter(name, float(default)).value)

        self.test_mode = str(self.declare_parameter('test_mode', 'all').value).lower()
        self.cup_height = dparam('cup_height', CUP_HEIGHT)
        self.cup_diameter = dparam('cup_diameter', CUP_DIAMETER)
        self.cup_gap = dparam('cup_gap', CUP_GAP)
        self.gripper_length = dparam('gripper_length', GRIPPER_LENGTH)
        self.grasp_depth = dparam('grasp_depth', GRASP_DEPTH)
        self.transit_clearance = dparam('transit_clearance', TRANSIT_CLEARANCE)
        self.place_release_offset = dparam('place_release_offset', PLACE_RELEASE_OFFSET)
        self.stack_release_offset = dparam('stack_release_offset', STACK_RELEASE_OFFSET)
        self.velocity_scale = dparam('velocity_scale', VELOCITY_SCALE)
        self.acceleration_scale = dparam('acceleration_scale', ACCELERATION_SCALE)
        self.offset_x = dparam('offset_x', OFFSET_X)
        self.offset_y = dparam('offset_y', OFFSET_Y)
        self.tape_offset_x = dparam('tape_offset_x', TAPE_OFFSET_X)
        self.tape_offset_y = dparam('tape_offset_y', TAPE_OFFSET_Y)
        self.right_sign_x = dparam('right_sign_x', RIGHT_SIGN_X)
        self.gripper_yaw_deg = dparam('gripper_yaw_deg', GRIPPER_YAW_DEG)
        self.observe_settle_sec = dparam('observe_settle_sec', OBSERVE_SETTLE_SEC)
        self.observe_window_sec = dparam('observe_window_sec', OBSERVE_WINDOW_SEC)
        self.observe_min_samples = int(
            self.declare_parameter('observe_min_samples', OBSERVE_MIN_SAMPLES).value
        )
        self.gripper_settle_sec = dparam('gripper_settle_sec', GRIPPER_SETTLE_SEC)
        self.look_closer = bool(self.declare_parameter('look_closer', LOOK_CLOSER).value)
        # <= 0: look from the camera height the start pose had.
        self.look_camera_z = dparam('look_camera_z', 0.0)
        self.remeasure_placed = bool(
            self.declare_parameter('remeasure_placed', REMEASURE_PLACED).value
        )
        # 'position' = partial close over the gripper socket, 'toggle' = /toggle_gripper.
        self.gripper_mode = str(self.declare_parameter('gripper_mode', 'position').value).lower()
        self.robot_ip = str(
            self.declare_parameter('robot_ip', os.environ.get('EE106_UR_ROBOT_IP', '')).value
        )
        self.cup_top_diameter = dparam('cup_top_diameter', CUP_TOP_DIAMETER)
        self.grip_squeeze = dparam('grip_squeeze', GRIP_SQUEEZE)
        self.gripper_max_width = dparam('gripper_max_width', GRIPPER_MAX_WIDTH)
        self.gripper_closed_pos = int(
            self.declare_parameter('gripper_closed_pos', GRIPPER_CLOSED_POS).value
        )
        self.gripper_speed = int(self.declare_parameter('gripper_speed', GRIPPER_SPEED).value)
        self.gripper_force = int(self.declare_parameter('gripper_force', GRIPPER_FORCE).value)
        # 0-255 = close to this position. -1 = compute it from the cup width and grip_squeeze.
        self.gripper_close_pos = int(
            self.declare_parameter('gripper_close_pos', GRIPPER_CLOSE_POS).value
        )
        self.allow_joint_fallback_with_cup = bool(
            self.declare_parameter('allow_joint_fallback_with_cup', False).value
        )
        # The UR7e gripper starts open. Set false if unsure: the node then toggles once at
        # startup and reads the reply ("Gripper closed"/"opened") to learn the real state.
        self.gripper_starts_open = bool(
            self.declare_parameter('gripper_starts_open', True).value
        )
        # dry_run: detect, compute every pick/place target and check MoveIt can reach it
        # (IK only). The arm and gripper never move.
        self.dry_run = bool(self.declare_parameter('dry_run', False).value)
        # test_mode:=restack / restack10 only. restack_cups = how many cups to move (in
        # UNSTACK_ORDER), so the restack can be tested one cup at a time; 0 = all of them.
        self.restack_cups = int(self.declare_parameter('restack_cups', 0).value)
        self.pyramid = CUP_IDS[:6]  # cups of the pyramid being restacked
        self.nest_step = dparam('nest_step', NEST_STEP)
        self.nest_release_offset = dparam('nest_release_offset', NEST_RELEASE_OFFSET)
        self.restack_dx = dparam('restack_dx', RESTACK_DX)
        self.restack_dy = dparam('restack_dy', RESTACK_DY)
        self.velocity_scale = max(0.05, min(1.0, self.velocity_scale))
        self.acceleration_scale = max(0.05, min(1.0, self.acceleration_scale))

        self.add_on_set_parameters_callback(self._on_parameter_change)

        self.create_subscription(PointStamped, '/tape_pose', lambda m: self._on_detection('tape', m), 10)
        for cup in CUP_IDS:
            self.create_subscription(
                PointStamped, f'/cup_{cup}_pose',
                lambda m, cup=cup: self._on_detection(cup, m), 10,
            )
        self.create_subscription(JointState, '/joint_states', self._on_joint_state, 1)

        self.exec_ac = ActionClient(
            self,
            FollowJointTrajectory,
            '/scaled_joint_trajectory_controller/follow_joint_trajectory',
        )
        self.gripper_cli = self.create_client(Trigger, '/toggle_gripper')
        self.switch_cli = self.create_client(SwitchController, '/controller_manager/switch_controller')
        self.scene_cli = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.moveit = MoveItClient(self, self.velocity_scale, self.acceleration_scale)

        self.joint_state = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.start_camera_z = None  # camera height at the start pose (first observation)
        self.start_joints = None
        self.gripper_open = True if self.gripper_starts_open else None

        # Measurements (base_link, calibration offsets already applied)
        self.table_z = None
        self.tape_xy = None
        self.cup_xy = {}
        self.placed = {}  # cup_id -> (x, y, bottom_z)
        self.nest = []  # cups in the restacked (nested) column, bottom first
        self.nest_xy = None

        self._obs = None  # active observation state
        self._scene_ids = set()  # collision objects this node has added to MoveIt
        self._obs_timer = None

        self.job_queue = self._build_job_queue()
        self._busy = False
        self._aborted = False
        self._started = False
        self._switch_requested = False
        self._startup_timer = self.create_timer(1.0, self._startup_check)

    # ------------------------------------------------------------------ setup

    def _build_job_queue(self):
        # testN = cups 1..N, all = the 6-cup pyramid, all10 = the 10-cup (four-high) one.
        # cup2 / cup3 = only that cup, with the earlier cups already placed by hand or a
        # previous run (they are located by their tags).
        modes = {
            'test1': [1],
            'test2': [1, 2],
            'test3': [1, 2, 3],
            'test4': [1, 2, 3, 4],
            'test5': [1, 2, 3, 4, 5],
            'all': [1, 2, 3, 4, 5, 6],
            # Four-high, 10-cup pyramid (continues from the 6-cup one).
            'test6': [1, 2, 3, 4, 5, 6],
            'test7': [1, 2, 3, 4, 5, 6, 7],
            'test8': [1, 2, 3, 4, 5, 6, 7, 8],
            'test9': [1, 2, 3, 4, 5, 6, 7, 8, 9],
            'all10': list(CUP_IDS),
            # Only one cup; the cups it sits on/beside must already be in place (seen by tag).
            'cup2': [2],
            'cup3': [3],
            'cup4': [4],
            'cup5': [5],
            'cup6': [6],
            'cup7': [7],
            'cup8': [8],
            'cup9': [9],
            'cup10': [10],
            # Separate feature: the full pyramid is already standing; nest it in one column.
            'restack': [],    # 6-cup pyramid
            'restack10': [],  # 10-cup pyramid
        }
        if self.test_mode not in modes:
            # Never guess: an unknown mode used to fall back to stacking all three cups.
            raise ValueError(
                f'Unknown test_mode "{self.test_mode}". Use one of: {", ".join(modes)}'
            )
        if self.test_mode == 'restack':
            return self._build_restack_queue(6)
        if self.test_mode == 'restack10':
            return self._build_restack_queue(10)
        cups = modes[self.test_mode]
        # cupN modes: every cup before N in the build order is assumed to be standing already.
        external = [c for c in CUP_IDS if c < cups[0]]
        # A standing cup with another standing cup on top has its tag hidden; its position is
        # then worked out from the cup on top (see _infer_hidden_refs).
        covered = {r for t in external for r in _layout_refs(t) if LAYOUT[t][0] == 'on'}
        queue = [('scene_clear',), ('gripper', 'open')]
        for i, cup in enumerate(cups):
            built = cups[:i]
            refs = _layout_refs(cup)
            # Cups standing before the run are measured by tag. Cups placed earlier in this run
            # keep the position the arm released them at (unless remeasure_placed).
            required = [cup] + [r for r in refs if r not in built and r not in covered]
            required += ['tape'] if cup == 1 else []
            placed_refs = list(external) + (list(built) if self.remeasure_placed else [])
            optional = [c for c in CUP_IDS if c != cup and c not in required]
            optional += [] if cup == 1 else ['tape']
            queue += [
                ('move_start',),
                ('observe', required, optional, placed_refs),
            ]
            # Look closer from straight above at what this pick and place depend on.
            if cup == 1:
                queue.append(('look_closer', 'tape', False))
            if i == 0:
                queue += [
                    ('look_closer', r, True) for r in external if r not in covered
                ]
            queue += [
                ('look_closer', cup, False),
                ('pick_place', cup),
            ]
        queue.append(('move_start',))
        if self.dry_run:
            # Nothing moves: measure everything once, then check every cup's poses in order,
            # assuming each cup lands exactly where it is sent.
            required = list(cups) + [c for c in external if c not in covered]
            required += ['tape'] if 1 in cups else []
            optional = [c for c in CUP_IDS if c not in required] + ['tape']
            queue = [('scene_clear',), ('observe', required, optional, external)]
            queue += [('pick_place', cup) for cup in cups]
            self.get_logger().warn('DRY RUN: the arm and gripper will NOT move.')
        self.get_logger().info(
            f'test_mode="{self.test_mode}": stacking cups {cups} '
            f'(vel_scale={self.velocity_scale:.2f}, acc_scale={self.acceleration_scale:.2f}).'
        )
        return queue

    def _build_restack_queue(self, size):
        """test_mode:=restack(10): take a standing pyramid apart and nest it in a column."""
        self.pyramid = CUP_IDS[:size]
        full = UNSTACK_ORDER[size]
        n = len(full) if self.restack_cups <= 0 else min(self.restack_cups, len(full))
        order = list(full[:n])
        # Only the top cup's tag is surely visible; hidden cups are found from the layout.
        # Other cups seen (e.g. spares on the table) become obstacles.
        top = full[0]
        observe = ('observe', [top], [c for c in CUP_IDS if c != top], list(self.pyramid))
        if self.dry_run:
            self.get_logger().warn('DRY RUN: the arm and gripper will NOT move.')
            queue = [('scene_clear',), observe, ('restack_init',)]
            queue += [('unstack', cup) for cup in order]
        else:
            queue = [('scene_clear',), ('gripper', 'open'), ('move_start',), observe,
                     ('restack_init',)]
            for cup in order:
                # Re-measure each cup from straight above once nothing sits on it any more.
                queue += [('look_closer', cup, True), ('unstack', cup)]
            queue.append(('move_start',))
        self.get_logger().info(
            f'test_mode="{self.test_mode}": nesting cups {order} from the standing '
            f'{size}-cup pyramid '
            f'(vel_scale={self.velocity_scale:.2f}, acc_scale={self.acceleration_scale:.2f}).'
        )
        return queue

    def _startup_check(self):
        if self._started:
            return
        if not self._switch_requested and self.switch_cli.service_is_ready():
            self._switch_requested = True
            self._request_trajectory_controller()

        missing = self.moveit.missing_services()
        if not self.scene_cli.service_is_ready():
            missing.append('/apply_planning_scene')
        if self.gripper_mode == 'toggle' and not self.gripper_cli.service_is_ready():
            missing.append('/toggle_gripper')
        if self.gripper_mode == 'position' and not self.robot_ip:
            self._abort(
                'gripper_mode is "position" but EE106_UR_ROBOT_IP is not set. '
                'Pass -p robot_ip:=<robot IP> (the IP enable_comms uses).'
            )
            return
        if not self.exec_ac.server_is_ready():
            missing.append('scaled_joint_trajectory_controller action')
        if self.joint_state is None:
            missing.append('/joint_states')
        if missing:
            self.get_logger().info(
                f'Waiting for: {", ".join(missing)}', throttle_duration_sec=5.0
            )
            return

        self._started = True
        self._startup_timer.cancel()
        self.get_logger().info('All robot interfaces are up. Starting the stacking sequence.')
        self.execute_jobs()

    def _request_trajectory_controller(self):
        req = SwitchController.Request()
        req.activate_controllers = ['scaled_joint_trajectory_controller']
        req.deactivate_controllers = [
            'freedrive_mode_controller',
            'forward_position_controller',
            'forward_velocity_controller',
        ]
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        self.switch_cli.call_async(req)

    def _on_parameter_change(self, params):
        for p in params:
            if p.type_ not in (Parameter.Type.DOUBLE, Parameter.Type.INTEGER):
                continue
            value = float(p.value)
            if p.name == 'velocity_scale':
                self.velocity_scale = max(0.05, min(1.0, value))
                self.moveit.vel_scale = self.velocity_scale
            elif p.name == 'acceleration_scale':
                self.acceleration_scale = max(0.05, min(1.0, value))
                self.moveit.acc_scale = self.acceleration_scale
            elif p.name in (
                'place_release_offset',
                'stack_release_offset',
                'nest_step',
                'nest_release_offset',
                'cup_height',
                'cup_diameter',
                'cup_gap',
                'transit_clearance',
                'grasp_depth',
                'gripper_yaw_deg',
            ):
                setattr(self, p.name, value)
            else:
                continue
            self.get_logger().info(f'Updated {p.name} to {value:.4f}')
        return SetParametersResult(successful=True)

    # --------------------------------------------------------------- callbacks

    def _on_joint_state(self, msg: JointState):
        self.joint_state = msg
        if self.start_joints is None:
            arm = _arm_only(msg)
            if len(arm.name) == len(UR_ARM_JOINTS):
                self.start_joints = arm
                self.get_logger().info('Recorded start pose (the arm returns here to look).')

    def _on_detection(self, key, msg: PointStamped):
        obs = self._obs
        if obs is None or key not in obs['samples']:
            return
        if self.get_clock().now() < obs['collect_after']:
            return
        obs['samples'][key].append((msg.point.x, msg.point.y, msg.point.z))

    # ------------------------------------------------------------- job runner

    def execute_jobs(self):
        if self._busy or self._aborted or not self._started:
            return
        if not self.job_queue:
            self.get_logger().info(f'Test mode "{self.test_mode}" finished!')
            if rclpy.ok():
                rclpy.shutdown()
            return

        job = self.job_queue.pop(0)
        kind, args = job[0], job[1:]
        handlers = {
            'gripper': self._job_gripper,
            'move_start': self._job_move_start,
            'observe': self._job_observe,
            'pick_place': self._job_pick_place,
            'move_linear': self._job_move_linear,
            'scene_remove': self._job_scene_remove,
            'scene_clear': self._job_scene_clear,
            'look_closer': self._job_look_closer,
            'scene_add_cup': self._job_scene_add_cup,
            'record_placed': self._job_record_placed,
            'restack_init': self._job_restack_init,
            'unstack': self._job_unstack,
            'record_nested': self._job_record_nested,
        }
        self._busy = True
        handlers[kind](*args)

    def _job_done(self):
        self._busy = False
        self.execute_jobs()

    def _abort(self, reason: str):
        if self._aborted:
            return
        self._aborted = True
        self.job_queue.clear()
        self.get_logger().error(f'ABORTING: {reason}')
        self.get_logger().error(
            'The arm has been left where it is (and the gripper unchanged). '
            'Fix the issue, move the arm back to the start pose, and relaunch.'
        )
        if rclpy.ok():
            rclpy.shutdown()

    def _after(self, seconds: float, fn):
        timer = None

        def fire():
            timer.cancel()
            self.destroy_timer(timer)
            fn()

        timer = self.create_timer(max(0.01, seconds), fire)

    # ------------------------------------------------------------- gripper

    def _grip_target(self):
        """(cup width at the grip height, commanded finger gap, Robotiq POS 0-255)."""
        frac = min(max(self.grasp_depth / self.cup_height, 0.0), 1.0)
        cup_w = self.cup_top_diameter + (self.cup_diameter - self.cup_top_diameter) * frac
        gap = max(cup_w - 2.0 * self.grip_squeeze, 0.0)
        if 0 <= self.gripper_close_pos <= 255:
            pos = self.gripper_close_pos
            est_gap = self.gripper_max_width * max(1.0 - pos / self.gripper_closed_pos, 0.0)
            return cup_w, est_gap, pos
        pos = round(self.gripper_closed_pos * (1.0 - gap / self.gripper_max_width))
        return cup_w, gap, int(min(max(pos, 0), 255))

    def _send_gripper_commands(self, commands):
        """Send Robotiq URCap commands; returns an error string or None."""
        try:
            with socket.create_connection((self.robot_ip, GRIPPER_PORT), timeout=2.0) as sock:
                sock.settimeout(0.5)
                for cmd in commands:
                    sock.sendall((cmd + '\n').encode('ascii'))
                    try:
                        reply = sock.recv(64).decode('ascii', 'ignore').strip()
                    except socket.timeout:
                        reply = ''
                    if reply and 'ack' not in reply.lower():
                        return f'gripper replied "{reply}" to "{cmd}"'
        except OSError as exc:
            return f'could not reach the gripper at {self.robot_ip}:{GRIPPER_PORT}: {exc}'
        return None

    def _job_gripper(self, want: str, attempt: int = 0):
        want_open = want == 'open'
        if self.gripper_mode == 'position':
            cup_w, gap, close_pos = self._grip_target()
            pos = 0 if want_open else close_pos
            error = self._send_gripper_commands([
                f'SET SPE {self.gripper_speed}',
                f'SET FOR {self.gripper_force}',
                f'SET POS {pos}',
                'SET GTO 1',
            ])
            if error:
                self._abort(error)
                return
            if want_open:
                self.get_logger().info('Gripper opened (POS 0).')
            else:
                self.get_logger().info(
                    f'Gripper closed to POS {pos}: finger gap {gap * 1000:.1f} mm on a '
                    f'{cup_w * 1000:.1f} mm wide cup (force {self.gripper_force}).'
                )
            self.gripper_open = want_open
            self._after(self.gripper_settle_sec, self._job_done)
            return

        if self.gripper_open is not None and self.gripper_open == want_open:
            self._job_done()
            return
        if not self.gripper_cli.service_is_ready():
            self._abort('/toggle_gripper is unavailable')
            return

        def on_toggled(future):
            try:
                response = future.result()
            except Exception as exc:
                self._abort(f'/toggle_gripper request failed: {exc}')
                return
            if response is None or not response.success:
                self._abort('/toggle_gripper did not report success')
                return
            text = (response.message or '').lower()
            if 'open' in text:
                self.gripper_open = True
            elif 'close' in text:
                self.gripper_open = False
            elif self.gripper_open is not None:
                self.gripper_open = not self.gripper_open
            else:
                # Unknown message and unknown prior state: assume the toggle did what we want.
                self.gripper_open = want_open
            self.get_logger().info(f'Gripper toggled: {response.message}')

            if self.gripper_open != want_open:
                if attempt >= 1:
                    self._abort(f'Gripper would not {want}')
                    return
                self._after(self.gripper_settle_sec, lambda: self._job_gripper(want, attempt + 1))
                return
            self._after(self.gripper_settle_sec, self._job_done)

        self.gripper_cli.call_async(Trigger.Request()).add_done_callback(on_toggled)

    # ------------------------------------------------------------- perception

    def _job_observe(self, required, optional, placed_refs=(), give_up_sec=None):
        keys = list(dict.fromkeys(list(required) + list(optional)))
        now = self.get_clock().now()
        if self.start_camera_z is None:
            cam = self._lookup(CAMERA_FRAME, 'base_link')
            if cam is not None:
                self.start_camera_z = cam.transform.translation.z
                self.get_logger().info(f'Start-pose camera height: z = {self.start_camera_z:.3f}')
        self._obs = {
            'required': list(required),
            'give_up_at': (
                None if give_up_sec is None
                else now + Duration(seconds=self.observe_settle_sec + give_up_sec)
            ),
            'placed_refs': list(placed_refs),
            'samples': {k: [] for k in keys},
            'collect_after': now + Duration(seconds=self.observe_settle_sec),
            'ready_at': now + Duration(seconds=self.observe_settle_sec + self.observe_window_sec),
        }
        self.get_logger().info(f'Looking for {", ".join(self._label(k) for k in keys)}...')
        self._obs_timer = self.create_timer(0.2, self._observe_tick)

    @staticmethod
    def _label(key):
        return 'tape' if key == 'tape' else f'Cup {key}'

    def _observe_tick(self):
        obs = self._obs
        if obs is None or self.get_clock().now() < obs['ready_at']:
            return
        missing = [
            k for k in obs['required'] if len(obs['samples'][k]) < self.observe_min_samples
        ]
        if missing and obs['give_up_at'] is not None and (
            self.get_clock().now() > obs['give_up_at']
        ):
            self.get_logger().warn(
                f'Could not see {", ".join(self._label(k) for k in missing)} from above; '
                'keeping the start-pose measurement.'
            )
        elif missing:
            self.get_logger().warn(
                f'Still waiting to see {", ".join(self._label(k) for k in missing)}...',
                throttle_duration_sec=5.0,
            )
            return

        self._obs_timer.cancel()
        self.destroy_timer(self._obs_timer)
        self._obs_timer = None
        self._obs = None

        medians = {}
        for key, pts in obs['samples'].items():
            if len(pts) >= self.observe_min_samples:
                medians[key] = tuple(statistics.median(p[i] for p in pts) for i in range(3))
                spread = max(
                    statistics.pstdev([p[i] for p in pts]) for i in range(3)
                )
                if spread > 0.01:
                    self.get_logger().warn(
                        f'{self._label(key)} detections are noisy (std {spread * 100:.1f} cm); '
                        'using the median.'
                    )

        if 'tape' in medians and 1 not in self.placed and 1 not in obs['placed_refs']:
            # The tape gives the table height; Cup 1's target only matters for Cup 1.
            # Once Cup 1 stands on the tape (placed this run, or already there in cupN modes)
            # the tape is covered and ignored; the table height then comes from the cup tags.
            tx, ty, tz = medians['tape']
            # Sanity check: cups waiting on the table have their tag one cup height above the
            # tape. If not, the "tape" is something else (e.g. the real tape is covered).
            table_tags = [
                medians[k][2] for k in CUP_IDS
                if k in medians and k not in obs['placed_refs'] and k not in self.placed
            ]
            if table_tags:
                tag_table_z = statistics.median(table_tags) - self.cup_height
                if abs(tz - tag_table_z) > TAG_HEIGHT_TOLERANCE:
                    self._abort(
                        f'The blue tape was detected at z={tz:.3f}, but the cup tags put the '
                        f'table at z={tag_table_z:.3f}. The tape is probably covered (is a cup '
                        'still sitting on it?) or something else blue is being detected. '
                        'Clear the tape and check /tape_points in RViz.'
                    )
                    return
            self.table_z = tz
            self.tape_xy = (tx + self.tape_offset_x, ty + self.tape_offset_y)
            self.get_logger().info(
                f'Tape: raw ({tx:.3f}, {ty:.3f}, {tz:.3f}) -> Cup 1 target '
                f'({self.tape_xy[0]:.3f}, {self.tape_xy[1]:.3f}), table z = {tz:.3f}'
            )
        if self.table_z is None:
            # Tape hidden under Cup 1 (cupN modes): each tag is on top of its cup, which stands
            # LEVEL cups above the table (unplaced cups are on the table).
            tag_zs = [
                medians[k][2] - (self._level(k, obs['placed_refs']) + 1) * self.cup_height
                for k in CUP_IDS if k in medians
            ]
            if not tag_zs:
                self._abort('No table height: neither the tape nor any cup tag was seen.')
                return
            self.table_z = statistics.median(tag_zs)
            self.get_logger().warn(
                f'Tape not visible; table z = tag height - cup height = {self.table_z:.3f}'
            )

        obstacles = []
        for key in CUP_IDS:
            if key not in medians:
                continue
            x, y, z = medians[key]
            self.cup_xy[key] = (x + self.offset_x, y + self.offset_y)
            level = self._level(key, obs['placed_refs'])
            expected_z = self.table_z + (level + 1) * self.cup_height
            self.get_logger().info(
                f'Cup {key}: tag raw ({x:.3f}, {y:.3f}, {z:.3f}) -> cup centre '
                f'({self.cup_xy[key][0]:.3f}, {self.cup_xy[key][1]:.3f})'
            )
            if abs(z - expected_z) > TAG_HEIGHT_TOLERANCE:
                self.get_logger().warn(
                    f'Cup {key} tag z={z:.3f} but expected {expected_z:.3f} '
                    f'({level + 1} cup heights above the table). '
                    'Check marker_length in aruco_detector and the cup_height parameter. '
                    'Heights are taken from the tape, so this does not affect the grasp.'
                )
            if key in obs['placed_refs']:
                # A cup already on the pyramid: use where it really is, not where it was sent.
                measured = (
                    self.cup_xy[key][0],
                    self.cup_xy[key][1],
                    self.table_z + level * self.cup_height,
                )
                if key in self.placed:
                    dx = measured[0] - self.placed[key][0]
                    dy = measured[1] - self.placed[key][1]
                    self.get_logger().info(
                        f'Cup {key} sits {dx * 1000:+.0f} mm x, {dy * 1000:+.0f} mm y from '
                        'where it was released; using the measured position.'
                    )
                self.placed[key] = measured
                if f'cup_{key}' in self._scene_ids:
                    obstacles.append(
                        self._cup_object(f'cup_{key}', 0, 0, 0, CollisionObject.REMOVE)
                    )
                obstacles.append(self._cup_object(f'placed_cup_{key}', *measured))
            elif key not in self.placed:
                obstacles.append(self._cup_object(f'cup_{key}', *self.cup_xy[key], self.table_z))

        if obstacles:
            self._apply_scene(obstacles, 'Updated unpicked cups in the planning scene', self._job_done)
        else:
            self._job_done()

    # ---------------------------------------------------------- pick & place

    def _grip_clearance_ok(self):
        cup_w, _, _ = self._grip_target()
        clearance = (self.gripper_max_width - cup_w) / 2.0
        if clearance < GRIPPER_MIN_CLEARANCE:
            self._abort(
                f'The cup is {cup_w * 1000:.1f} mm wide at the grip height but the gripper opens '
                f'only {self.gripper_max_width * 1000:.0f} mm. Use a smaller grasp_depth.'
            )
            return False
        self.get_logger().info(
            f'Open fingers clear the cup by {clearance * 1000:.1f} mm per side at the grip height.'
        )
        return True

    def _compute_place_target(self, cup_id: int):
        """Return (x, y, support_z): where the placed cup's base centre goes."""
        rule = LAYOUT[cup_id]
        if rule[0] == 'tape':
            return self.tape_xy[0], self.tape_xy[1], self.table_z
        # Every other cup ignores the tape and is placed relative to cups already placed.
        if rule[0] == 'beside':
            ref = self.placed[rule[1]]
            step_x = self.right_sign_x * (self.cup_diameter + self.cup_gap)
            return ref[0] + step_x, ref[1], ref[2]
        # 'on': midpoint of where the two supporting cups really are, one cup height up.
        a, b = self.placed[rule[1]], self.placed[rule[2]]
        return (
            0.5 * (a[0] + b[0]),
            0.5 * (a[1] + b[1]),
            max(a[2], b[2]) + self.cup_height,
        )

    def _infer_hidden_refs(self, cup_id):
        """Locate a placed cup whose tag is hidden by the cup sitting on it.

        A cup T 'on' (A, B) sits at the midpoint of A and B, so A = 2 T - B. If B is hidden
        too, A and B are taken as half a cup spacing either side of T along the row
        (B is always on the right_sign_x side of A in LAYOUT).
        """
        half = 0.5 * self.right_sign_x * (self.cup_diameter + self.cup_gap)
        for ref in _layout_refs(cup_id):
            if ref in self.placed:
                continue
            for top, rule in LAYOUT.items():
                if rule[0] != 'on' or ref not in rule[1:] or top not in self.placed:
                    continue
                t = self.placed[top]
                other = rule[2] if rule[1] == ref else rule[1]
                if other in self.placed:
                    o = self.placed[other]
                    xy, how = (2 * t[0] - o[0], 2 * t[1] - o[1]), f'Cups {top} and {other}'
                else:
                    sign = -1.0 if ref == rule[1] else 1.0
                    xy, how = (t[0] + sign * half, t[1]), f'Cup {top} and the cup spacing'
                self.placed[ref] = (xy[0], xy[1], t[2] - self.cup_height)
                self.get_logger().info(
                    f'Cup {ref} tag is hidden under Cup {top}; located it from {how} at '
                    f'({xy[0]:.3f}, {xy[1]:.3f}).'
                )
                break

    def _level(self, cup_id, placed_refs=()):
        """Cups below this cup's base: its LAYOUT level once placed, 0 while on the table."""
        placed = cup_id in self.placed or cup_id in placed_refs
        return LEVEL[cup_id] if placed else 0

    def _tallest_top(self):
        """Height of the highest cup top standing anywhere (unpicked cups: table + H)."""
        tops = [self.table_z + self.cup_height]
        tops += [bottom + self.cup_height for (_, _, bottom) in self.placed.values()]
        if self.nest:
            tops.append(self._nest_bottom(len(self.nest) - 1) + self.cup_height)
        return max(tops)

    def _job_pick_place(self, cup_id: int):
        if cup_id not in self.cup_xy:
            self._abort(f'No measurement for Cup {cup_id}.')
            return
        if cup_id == 1 and self.tape_xy is None:
            self._abort('No measurement for the tape.')
            return
        self._infer_hidden_refs(cup_id)
        missing_refs = [c for c in _layout_refs(cup_id) if c not in self.placed]
        if missing_refs:
            self._abort(f'Cup {cup_id} needs Cup(s) {missing_refs} placed first.')
            return

        cx, cy = self.cup_xy[cup_id]
        if not self._grip_clearance_ok():
            return
        # Fingertips above the cup's bottom: grasp_depth below its top (never below 5 mm).
        grasp_h = max(self.cup_height - self.grasp_depth, 0.005)
        grasp_tip = self.table_z + grasp_h
        px, py, support_z = self._compute_place_target(cup_id)
        # The held cup's bottom must clear the tallest cup top anywhere by transit_clearance
        # (the structure grows: e.g. Cup 4 is carried over Cup 3).
        transit_tip = max(self._tallest_top(), support_z) + grasp_h + self.transit_clearance
        stacked = LAYOUT[cup_id][0] == 'on'
        if stacked:
            # The rim (cup_diameter) must land on the tops (cup_top_diameter) of both cups.
            a, b = LAYOUT[cup_id][1], LAYOUT[cup_id][2]
            ca, cb = self.placed[a], self.placed[b]
            spacing = math.hypot(cb[0] - ca[0], cb[1] - ca[1])
            lo = self.cup_diameter - 0.005  # supporting cups (nearly) touching
            hi = self.cup_diameter + self.cup_top_diameter - 0.008  # rim still 4 mm on each top
            self.get_logger().info(
                f'Cups {a} and {b} are {spacing * 1000:.0f} mm apart (OK range '
                f'{lo * 1000:.0f}-{hi * 1000:.0f} mm); Cup {cup_id} goes on their midpoint.'
            )
            if not lo <= spacing <= hi:
                self._abort(
                    f'Cups {a} and {b} are {spacing * 1000:.0f} mm apart, so Cup {cup_id} '
                    f'would not rest on both (they should be '
                    f'{self.cup_diameter + self.cup_gap:.3f} m apart).'
                )
                return
        # Don't set a cup down on top of / into a cup that is still waiting on the table.
        for other, (ox, oy) in self.cup_xy.items():
            if other == cup_id or other in self.placed or stacked:
                continue
            if math.hypot(ox - px, oy - py) < self.cup_diameter + 0.005:
                self._abort(
                    f'Cup {other} is standing where Cup {cup_id} should go '
                    f'({px:.3f}, {py:.3f}). Move Cup {other} out of the way.'
                )
                return
        release_offset = self.stack_release_offset if stacked else self.place_release_offset
        release_tip = support_z + grasp_h + release_offset

        self.get_logger().info(
            f'Cup {cup_id}: pick at ({cx:.3f}, {cy:.3f}), place at ({px:.3f}, {py:.3f}) '
            f'on z={support_z:.3f}. Fingertip heights: grasp {grasp_tip:.3f}, '
            f'release {release_tip:.3f}, transit {transit_tip:.3f}'
        )

        if self.dry_run:
            # Later cups in the dry run are checked as if this one landed on its target.
            self.placed[cup_id] = (px, py, support_z)
            cup_w, gap, close_pos = self._grip_target()
            self.get_logger().info(
                f'DRY RUN gripper ({self.gripper_mode} mode): would close to POS {close_pos} '
                f'= {gap * 1000:.1f} mm finger gap on a {cup_w * 1000:.1f} mm wide cup.'
            )
            self._dry_run_check(
                cup_id,
                [
                    ('above cup', cx, cy, transit_tip),
                    ('grasp', cx, cy, grasp_tip),
                    ('above target', px, py, transit_tip),
                    ('release', px, py, release_tip),
                ],
            )
            return

        fallback_loaded = self.allow_joint_fallback_with_cup
        steps = [
            ('scene_remove', f'cup_{cup_id}'),
            ('move_linear', cx, cy, transit_tip, f'Cup {cup_id}: move above cup', True),
            ('move_linear', cx, cy, grasp_tip, f'Cup {cup_id}: descend to grasp', False),
            ('gripper', 'close'),
            ('move_linear', cx, cy, transit_tip, f'Cup {cup_id}: lift', False),
            ('move_linear', px, py, transit_tip, f'Cup {cup_id}: carry', fallback_loaded),
            ('move_linear', px, py, release_tip, f'Cup {cup_id}: lower onto target', False),
            ('gripper', 'open'),
            ('record_placed', cup_id, px, py, support_z),
            ('move_linear', px, py, transit_tip, f'Cup {cup_id}: retreat up', False),
            ('scene_add_cup', f'placed_cup_{cup_id}', px, py, support_z),
        ]
        self.job_queue = steps + self.job_queue
        self._job_done()

    # -------------------------------------------------------------- restack

    def _nest_bottom(self, index):
        """Bottom height of the index-th cup (0 = on the table) in the nested column."""
        return self.table_z + index * self.nest_step

    def _job_restack_init(self):
        """Fill in hidden pyramid cups from the row geometry and choose the column location."""
        known = [c for c in self.pyramid if c in self.placed]
        if not known:
            self._abort('Restack: no pyramid cup has been located.')
            return
        step = self.right_sign_x * (self.cup_diameter + self.cup_gap)
        # Cup 1's base centre, from every cup that was seen (the row runs along base_link x).
        ox = statistics.median(self.placed[c][0] - ROW_POS[c] * step for c in known)
        oy = statistics.median(self.placed[c][1] for c in known)
        obstacles = []
        for c in self.pyramid:
            if c not in self.placed:
                self.placed[c] = (
                    ox + ROW_POS[c] * step, oy, self.table_z + LEVEL[c] * self.cup_height
                )
                self.get_logger().info(
                    f'Restack: Cup {c} tag hidden; assuming it at '
                    f'({self.placed[c][0]:.3f}, {self.placed[c][1]:.3f}) from the pyramid layout.'
                )
                obstacles.append(self._cup_object(f'placed_cup_{c}', *self.placed[c]))
            self.cup_xy[c] = self.placed[c][:2]  # look_closer starts from here

        cup1 = self.placed[1]
        self.nest_xy = (
            cup1[0] + self.restack_dx * self.right_sign_x, cup1[1] + self.restack_dy
        )
        nx, ny = self.nest_xy
        others = [(c, x, y) for c, (x, y, _) in self.placed.items()]
        others += [(c, x, y) for c, (x, y) in self.cup_xy.items() if c not in self.pyramid]
        for c, x, y in others:
            if math.hypot(x - nx, y - ny) < self.cup_diameter + 2.0 * CUP_OBSTACLE_MARGIN:
                self._abort(
                    f'Restack spot ({nx:.3f}, {ny:.3f}) is too close to Cup {c} at '
                    f'({x:.3f}, {y:.3f}). Increase restack_dx / restack_dy.'
                )
                return
        self.get_logger().info(
            f'Restack: column at ({nx:.3f}, {ny:.3f}), '
            f'{math.hypot(nx, ny):.3f} m from the robot base.'
        )
        if obstacles:
            self._apply_scene(
                obstacles, 'Added hidden pyramid cups to the planning scene', self._job_done
            )
        else:
            self._job_done()

    def _job_unstack(self, cup_id):
        if cup_id not in self.placed:
            self._abort(f'Restack: Cup {cup_id} is not on the pyramid.')
            return
        above = [
            t for t, rule in LAYOUT.items()
            if rule[0] == 'on' and cup_id in rule[1:] and t in self.placed
        ]
        if above:
            self._abort(f'Restack: Cup(s) {above} still sit on Cup {cup_id}.')
            return
        if not self._grip_clearance_ok():
            return

        cx, cy, bottom = self.placed[cup_id]
        nx, ny = self.nest_xy
        index = len(self.nest)
        nest_bottom = self._nest_bottom(index)
        grasp_h = max(self.cup_height - self.grasp_depth, 0.005)
        grasp_tip = bottom + grasp_h
        if index == 0:
            release_bottom = nest_bottom + self.place_release_offset
        else:
            # Lowered over the column to just above its nested height, then let go:
            # the taper centres it as it drops the last nest_release_offset.
            release_bottom = nest_bottom + self.nest_release_offset
        release_tip = release_bottom + grasp_h
        # The held cup clears the pyramid (this cup included) and the column.
        transit_tip = self._tallest_top() + grasp_h + self.transit_clearance

        self.get_logger().info(
            f'Restack Cup {cup_id} (#{index + 1} in the column): pick at ({cx:.3f}, {cy:.3f}) '
            f'from z={bottom:.3f}, nest at ({nx:.3f}, {ny:.3f}) with bottom z={nest_bottom:.3f}. '
            f'Fingertip heights: grasp {grasp_tip:.3f}, release {release_tip:.3f}, '
            f'transit {transit_tip:.3f}'
        )

        if self.dry_run:
            # Later cups are checked as if this one landed in the column.
            del self.placed[cup_id]
            self.nest.append(cup_id)
            self._dry_run_check(
                cup_id,
                [
                    ('above cup', cx, cy, transit_tip),
                    ('grasp', cx, cy, grasp_tip),
                    ('above column', nx, ny, transit_tip),
                    ('column release', nx, ny, release_tip),
                ],
            )
            return

        steps = [
            ('scene_remove', f'placed_cup_{cup_id}'),
            ('move_linear', cx, cy, transit_tip, f'Restack Cup {cup_id}: move above cup', True),
            ('move_linear', cx, cy, grasp_tip, f'Restack Cup {cup_id}: descend to grasp', False),
            ('gripper', 'close'),
            ('move_linear', cx, cy, transit_tip, f'Restack Cup {cup_id}: lift', False),
            ('move_linear', nx, ny, transit_tip, f'Restack Cup {cup_id}: carry',
             self.allow_joint_fallback_with_cup),
            ('move_linear', nx, ny, release_tip, f'Restack Cup {cup_id}: lower onto column',
             False),
            ('gripper', 'open'),
            ('record_nested', cup_id, nx, ny, nest_bottom),
            ('move_linear', nx, ny, transit_tip, f'Restack Cup {cup_id}: retreat up', False),
            ('scene_add_cup', f'nest_cup_{cup_id}', nx, ny, nest_bottom),
        ]
        self.job_queue = steps + self.job_queue
        self._job_done()

    def _job_record_nested(self, cup_id, x, y, bottom_z):
        self.placed.pop(cup_id, None)
        self.nest.append(cup_id)
        self.get_logger().info(
            f'Cup {cup_id} nested at ({x:.3f}, {y:.3f}), bottom z={bottom_z:.3f} '
            f'({len(self.nest)} cups in the column).'
        )
        self._job_done()

    def _dry_run_check(self, cup_id, targets, results=None):
        results = [] if results is None else results
        if not targets:
            failed = [label for label, ok in results if not ok]
            if failed:
                self._abort(f'DRY RUN: Cup {cup_id} unreachable at: {", ".join(failed)}')
            else:
                self.get_logger().info(
                    f'DRY RUN: all Cup {cup_id} pick/place poses are reachable. '
                    'Rerun with dry_run:=false to move the arm.'
                )
                self._job_done()
            return
        label, x, y, tip_z = targets[0]
        pose = self._tool_pose(x, y, tip_z)

        def on_ik(joints):
            ok = joints is not None
            self.get_logger().info(
                f'DRY RUN [{label}] fingertips ({x:.3f}, {y:.3f}, {tip_z:.3f}), '
                f'tool0 z={pose.position.z:.3f}: {"reachable" if ok else "NOT REACHABLE"}'
            )
            self._dry_run_check(cup_id, targets[1:], results + [(label, ok)])

        self.moveit.compute_ik_async(_arm_only(self.joint_state), pose, on_ik)

    def _lookup(self, child, parent):
        try:
            return self.tf_buffer.lookup_transform(parent, child, rclpy.time.Time())
        except TransformException as exc:
            self.get_logger().warn(f'TF {parent} -> {child} unavailable: {exc}')
            return None

    def _camera_offset_in_base(self):
        """Camera position relative to tool0, in base_link axes, with the tool pointing down."""
        tf = self._lookup(CAMERA_FRAME, 'tool0')
        if tf is None:
            return None
        t = tf.transform.translation
        v = (t.x, t.y, t.z)
        qx, qy, qz, qw = _tool_down_quaternion(math.radians(self.gripper_yaw_deg))
        # Rotate v by the unit quaternion (qx, qy, qz, qw).
        u = (qx, qy, qz)
        c1 = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        c1 = tuple(2.0 * c for c in c1)
        c2 = (u[1] * c1[2] - u[2] * c1[1], u[2] * c1[0] - u[0] * c1[2], u[0] * c1[1] - u[1] * c1[0])
        return tuple(v[i] + qw * c1[i] + c2[i] for i in range(3))

    def _job_look_closer(self, key, as_placed):
        """Put the camera straight above `key` and measure it again."""
        if not self.look_closer or self.dry_run:
            self._job_done()
            return
        estimate = self.tape_xy if key == 'tape' else self.cup_xy.get(key)
        offset = self._camera_offset_in_base()
        if estimate is None or offset is None:
            self.get_logger().warn(f'Cannot look closer at {self._label(key)}; skipping.')
            self._job_done()
            return
        cam_z = self.look_camera_z if self.look_camera_z > 0.0 else self.start_camera_z
        if cam_z is None:
            self.get_logger().warn('Start-pose camera height unknown; skipping look-closer.')
            self._job_done()
            return
        # Never bring the fingertips closer than 5 cm above the tallest cup.
        tip_z = max(
            cam_z - offset[2] - self.gripper_length,
            self._tallest_top() + 0.05,
        )
        x, y = estimate[0] - offset[0], estimate[1] - offset[1]
        self.job_queue = [
            ('move_linear', x, y, tip_z, f'look closer at {self._label(key)}', True),
            (
                'observe', [key], [],
                [key] if as_placed else [],
                LOOK_GIVE_UP_SEC,
            ),
        ] + self.job_queue
        self._job_done()

    def _job_record_placed(self, cup_id, x, y, bottom_z):
        self.placed[cup_id] = (x, y, bottom_z)
        self.get_logger().info(f'Cup {cup_id} released at ({x:.3f}, {y:.3f}, {bottom_z:.3f}).')
        self._job_done()

    # --------------------------------------------------------------- motion

    def _tool_pose(self, x: float, y: float, tip_z: float) -> Pose:
        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(tip_z + self.gripper_length)
        qx, qy, qz, qw = _tool_down_quaternion(math.radians(self.gripper_yaw_deg))
        pose.orientation.x = qx
        pose.orientation.y = qy
        pose.orientation.z = qz
        pose.orientation.w = qw
        return pose

    def _job_move_linear(self, x, y, tip_z, label, allow_joint_fallback):
        pose = self._tool_pose(x, y, tip_z)
        self.get_logger().info(
            f'[{label}] straight-line move to fingertips ({x:.3f}, {y:.3f}, {tip_z:.3f})'
        )

        def on_path(traj, fraction):
            problem = None
            if traj is None:
                problem = 'no Cartesian path'
            elif fraction < CARTESIAN_MIN_FRACTION:
                problem = f'only {fraction * 100:.0f}% of the straight line is reachable'
            elif not self._is_smooth(traj):
                problem = 'the straight-line path contains a joint flip'

            if problem is None:
                timed = _retime_if_untimed(traj, max_joint_vel=1.0)
                # move_group times Cartesian paths at full speed; slow them down here.
                self._execute(_scale_joint_trajectory(timed, self.velocity_scale), label)
            elif allow_joint_fallback:
                self.get_logger().warn(f'[{label}] {problem}; using a collision-aware joint plan.')
                self._move_joint_space(pose, label)
            else:
                self._abort(
                    f'[{label}] {problem}. Refusing to use a free-form path here because it '
                    'could swing the gripper/cup into other cups. Move the cups/tape closer to '
                    'the robot or adjust the start pose.'
                )

        self.moveit.cartesian_path_async([pose], True, on_path)

    @staticmethod
    def _is_smooth(traj: JointTrajectory) -> bool:
        for a, b in zip(traj.points, traj.points[1:]):
            if any(abs(p - q) > MAX_JOINT_STEP_RAD for p, q in zip(a.positions, b.positions)):
                return False
        return True

    def _move_joint_space(self, pose: Pose, label: str):
        def on_ik(joints):
            if joints is None:
                self._abort(f'[{label}] no IK solution')
                return
            self._plan_and_execute(joints, label)

        self.moveit.compute_ik_async(_arm_only(self.joint_state), pose, on_ik)

    def _plan_and_execute(self, target: JointState, label: str):
        def on_plan(traj):
            if traj is None:
                self._abort(f'[{label}] motion planning failed')
                return
            self._execute(traj, label)  # already velocity/acceleration scaled by MoveIt

        self.moveit.plan_to_joints_async(target, on_plan)

    def _job_move_start(self):
        if self.start_joints is None:
            self._abort('Start pose was never recorded (/joint_states missing?)')
            return
        current = dict(zip(self.joint_state.name, self.joint_state.position))
        if all(
            abs(current.get(n, 1e9) - p) < 0.01
            for n, p in zip(self.start_joints.name, self.start_joints.position)
        ):
            self._job_done()
            return
        self.get_logger().info('[start pose] returning to look at the workspace')
        self._plan_and_execute(self.start_joints, 'start pose')

    def _execute(self, traj: JointTrajectory, label: str):
        if len(traj.points) < 2:
            self.get_logger().info(f'[{label}] already there.')
            self._job_done()
            return
        if not self.exec_ac.server_is_ready():
            self._abort('Trajectory action server is unavailable.')
            return
        self.get_logger().info(f'[{label}] executing ({_traj_duration_sec(traj):.1f} s)')
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj

        def on_result(future):
            try:
                wrapped = future.result()
            except Exception as exc:
                self._abort(f'[{label}] execution error: {exc}')
                return
            # GoalStatus.STATUS_SUCCEEDED == 4
            if wrapped.status != 4 or wrapped.result.error_code != 0:
                self._abort(
                    f'[{label}] trajectory did not finish (status {wrapped.status}, '
                    f'error {wrapped.result.error_code}: {wrapped.result.error_string})'
                )
                return
            self._job_done()

        def on_sent(future):
            try:
                handle = future.result()
            except Exception as exc:
                self._abort(f'[{label}] could not send trajectory: {exc}')
                return
            if handle is None or not handle.accepted:
                self._abort(f'[{label}] trajectory goal rejected')
                return
            handle.get_result_async().add_done_callback(on_result)

        self.exec_ac.send_goal_async(goal).add_done_callback(on_sent)

    # -------------------------------------------------------- planning scene

    def _cup_object(self, obj_id, x, y, bottom_z, operation=CollisionObject.ADD):
        co = CollisionObject()
        co.id = obj_id
        co.header.frame_id = 'base_link'
        co.operation = operation
        if operation == CollisionObject.ADD:
            prim = SolidPrimitive(type=SolidPrimitive.CYLINDER)
            prim.dimensions = [
                float(self.cup_height),
                float(self.cup_diameter / 2.0 + CUP_OBSTACLE_MARGIN),
            ]
            pose = Pose()
            pose.position.x = float(x)
            pose.position.y = float(y)
            pose.position.z = float(bottom_z + self.cup_height / 2.0)
            pose.orientation.w = 1.0
            co.primitives.append(prim)
            co.primitive_poses.append(pose)
        return co

    def _apply_scene(self, objects, success_msg, then):
        if not self.scene_cli.service_is_ready():
            self.get_logger().warn('/apply_planning_scene unavailable; scene not updated.')
            then()
            return
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = list(objects)

        def on_done(future):
            try:
                ok = future.result() is not None and future.result().success
            except Exception:
                ok = False
            if ok:
                for obj in objects:
                    if obj.operation == CollisionObject.REMOVE:
                        self._scene_ids.discard(obj.id)
                    else:
                        self._scene_ids.add(obj.id)
                self.get_logger().info(success_msg)
            else:
                self.get_logger().warn(f'Planning-scene update not applied ({success_msg}).')
            then()

        self.scene_cli.call_async(ApplyPlanningScene.Request(scene=scene)).add_done_callback(on_done)

    def _job_scene_clear(self):
        """Remove cup cylinders left in MoveIt by earlier runs (the table stays)."""
        if not self.scene_cli.service_is_ready():
            self._job_done()
            return
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = [
            self._cup_object(f'{prefix}cup_{k}', 0, 0, 0, CollisionObject.REMOVE)
            for prefix in ('', 'placed_', 'nest_')
            for k in CUP_IDS
        ]

        def on_done(_future):
            # MoveIt reports failure for ids that were not there; that is expected.
            self._scene_ids.clear()
            self.get_logger().info('Cleared cup cylinders left over from earlier runs.')
            self._job_done()

        self.scene_cli.call_async(ApplyPlanningScene.Request(scene=scene)).add_done_callback(on_done)

    def _job_scene_remove(self, obj_id):
        if obj_id not in self._scene_ids:
            self._job_done()
            return
        self._apply_scene(
            [self._cup_object(obj_id, 0.0, 0.0, 0.0, CollisionObject.REMOVE)],
            f'Removed {obj_id} from the planning scene (about to grasp it)',
            self._job_done,
        )

    def _job_scene_add_cup(self, obj_id, x, y, bottom_z):
        self._apply_scene(
            [self._cup_object(obj_id, x, y, bottom_z)],
            f'Added {obj_id} to the planning scene',
            self._job_done,
        )


def main(args=None):
    rclpy.init(args=args)
    node = PyramidTestRunner()
    failed = False
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        failed = True
    except ExternalShutdownException:
        pass
    finally:
        # Non-zero exit after an abort or Ctrl+C, so a chained command
        # (e.g. build && restack) does not continue.
        failed = failed or node._aborted
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
