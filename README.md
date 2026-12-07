# eecs106a-final-project
Repository for EECS 106A final project

## Bringup

This launch expects the course UR7e communication setup to be started separately; it does not start the UR driver or controller manager.
Its TF node waits for RealSense's internal camera transforms, then mounts `camera_link` to the wrist while preserving the configured depth-optical pose.

Build and source the workspace:

```bash
cd ~/ros_workspaces/eecs106a-final-project
colcon build --packages-up-to planning
source install/setup.bash
```

In one terminal, start robot communications as in the lab instructions:

```bash
ros2 run ur7e_utils enable_comms
```

Then launch the project nodes (including MoveIt, RealSense, perception, and planning support):

```bash
ros2 launch planning final_project_bringup.launch.py
```

If MoveIt is already running, avoid starting a second instance:

```bash
ros2 launch planning final_project_bringup.launch.py launch_moveit:=false
```

Start cup-tag detection in a separate sourced terminal:

```bash
ros2 run planning aruco_detector
```

The detector expects `DICT_5X5_50` tags with IDs 1, 2, and 3. Its default marker side length is 0.05 m; mount each tag flat on a rigid backing and orient it toward the camera.

Before commanding motion, verify `/cup_1_pose` and `/tape_pose` match the real tag and tape locations. The pick-and-place code treats the detected tag's Z coordinate as the cup top and uses the configured cup dimensions, gripper length, and XY offsets; verify those values for your setup. Put the arm in a safe start pose with the gripper open, clear the work area, and keep the emergency stop accessible.

Run a single-cup pick-and-place test from another sourced terminal:

```bash
ros2 run planning main --ros-args \
  -p test_mode:=test1 \
  -p velocity_scale:=0.1 \
  -p acceleration_scale:=0.1
```
