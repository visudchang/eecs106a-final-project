import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    ur_type = LaunchConfiguration('ur_type')
    launch_rviz = LaunchConfiguration('launch_rviz')
    launch_moveit = LaunchConfiguration('launch_moveit')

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

    return LaunchDescription(
        [
            DeclareLaunchArgument('ur_type', default_value='ur7e'),
            DeclareLaunchArgument('launch_rviz', default_value='true'),
            DeclareLaunchArgument(
                'launch_moveit',
                default_value='true',
                description='Set false if MoveIt is already running.',
            ),
            moveit_launch,
            realsense_launch,
            perception_node,
            planning_tf_node,
            planning_scene_obstacles_node,
        ]
    )
