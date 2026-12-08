import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    ur_type = LaunchConfiguration('ur_type')
    launch_rviz = LaunchConfiguration('launch_rviz')
    launch_moveit = LaunchConfiguration('launch_moveit')
    run_pick_place = LaunchConfiguration('run_pick_place')

    moveit_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('ur_moveit_config'),
                'launch',
                'ur_moveit.launch.py',
            )
        ),
        launch_arguments={
            'ur_type': ur_type,
            'launch_rviz': launch_rviz,
        }.items(),
        condition=IfCondition(launch_moveit),
    )

    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('realsense2_camera'),
                'launch',
                'rs_launch.py',
            )
        ),
        launch_arguments={
            'pointcloud.enable': 'true',
            'rgb_camera.color_profile': '1920x1080x30',
        }.items(),
    )

    perception_node = Node(
        package='perception',
        executable='process_pointcloud',
        name='process_pointcloud',
        output='screen',
    )

    planning_tf_node = Node(
        package='planning',
        executable='tf',
        name='tf_node',
        output='screen',
    )

    planning_scene_obstacles_node = Node(
        package='planning',
        executable='planning_scene_obstacles',
        name='planning_scene_obstacles',
        output='screen',
        parameters=[
            {
                'obstacles_config': os.path.join(
                    get_package_share_directory('planning'),
                    'config',
                    'obstacles.yaml',
                )
            }
        ],
    )

    aruco_detector_node = Node(
        package='planning',
        executable='aruco_detector',
        name='aruco_cup_detector',
        output='screen',
        # Physical side length of the printed tag (black square, not the white border).
        parameters=[
            {
                'marker_length': ParameterValue(
                    LaunchConfiguration('marker_length'), value_type=float
                ),
                # One tag per cup: IDs 1-10 (DICT_5X5_50, same printed size).
                'tag_ids': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            }
        ],
    )

    # The pick-and-place node waits for MoveIt, the trajectory controller and
    # /toggle_gripper itself; the delay only keeps startup logs readable.
    pick_place_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='planning',
                executable='main',
                name='pyramid_test_runner',
                output='screen',
                parameters=[
                    {
                        'test_mode': LaunchConfiguration('test_mode'),
                        'dry_run': ParameterValue(
                            LaunchConfiguration('dry_run'), value_type=bool
                        ),
                        'velocity_scale': ParameterValue(
                            LaunchConfiguration('velocity_scale'), value_type=float
                        ),
                        'acceleration_scale': ParameterValue(
                            LaunchConfiguration('acceleration_scale'), value_type=float
                        ),
                    }
                ],
                condition=IfCondition(run_pick_place),
            )
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument('ur_type', default_value='ur7e'),
            DeclareLaunchArgument('launch_rviz', default_value='true'),
            DeclareLaunchArgument(
                'launch_moveit',
                default_value='true',
                description='Set false if MoveIt is already running.',
            ),
            DeclareLaunchArgument(
                'run_pick_place',
                default_value='false',
                description='true = also start the cup-stacking node, which MOVES THE ARM.',
            ),
            DeclareLaunchArgument(
                'test_mode',
                default_value='all',
                description='testN = cups 1..N, all = 6-cup pyramid, all10 = 10-cup pyramid, restack(10) = nest a standing pyramid.',
            ),
            DeclareLaunchArgument(
                'marker_length',
                default_value='0.0254',
                description='ArUco tag side length in meters (1 inch).',
            ),
            DeclareLaunchArgument(
                'dry_run',
                default_value='false',
                description='true = detect and check reachability only; the arm does not move.',
            ),
            DeclareLaunchArgument('velocity_scale', default_value='0.15'),
            DeclareLaunchArgument('acceleration_scale', default_value='0.15'),
            moveit_launch,
            realsense_launch,
            perception_node,
            planning_tf_node,
            planning_scene_obstacles_node,
            aruco_detector_node,
            pick_place_node,
        ]
    )
