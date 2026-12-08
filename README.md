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

Put the arm in the start ("look") pose: tool pointing down, with the camera seeing the
blue tape and all three cup tags. Clear the work area and keep the emergency stop within reach.
Then run the whole pipeline (MoveIt, RealSense, tape + ArUco detection, planning scene, and
the cup-stacking node) with **one command**:

```bash
ros2 launch planning final_project_bringup.launch.py run_pick_place:=true
```

Without `run_pick_place:=true` the launch only starts perception, MoveIt and RViz; the arm does not move.

Useful launch arguments:

| argument | default | meaning |
|---|---|---|
| `dry_run` | `false` | `true` = detect and check reachability only, no motion |
| `test_mode` | `all` | `test1`…`test5` = build cups 1 to N, `all` = all six; `cupN` = only cup N, the cups before it already standing |
| `velocity_scale` / `acceleration_scale` | `0.15` | fraction of max joint speed/accel |
| `run_pick_place` | `false` | `true` = also start the stacking node (moves the arm) |
| `launch_moveit` | `true` | `false` if MoveIt is already running |

Example first test: `ros2 launch planning final_project_bringup.launch.py run_pick_place:=true test_mode:=test1 velocity_scale:=0.1 acceleration_scale:=0.1`

### What the stacking node does

1. Opens the gripper and records the current pose as the start pose.
2. From the start pose, takes the median of ~1.5 s of tape and tag detections.
   The tape centroid is the **centre of Cup 1's base**, and the tape's z is used as the table height.
   Tags give only each cup's XY. Cup bottoms are taken to be on the table.
Structure (tags 1-6): bottom row 1 2 4 along +X (`cup_diameter + cup_gap` apart, cup 1 on the tape), cups 3 and 5 on top of 1-2 and 2-4, cup 6 on top of 3-5. Cups are built in number order.

3. For each cup: straight down until the fingertips are `grasp_depth` (1 cm) below the top of the cup, then close the gripper, lift straight up to a
   transit height (the held cup clears every other cup by `transit_clearance`, 6 cm), move horizontally, lower straight down, release
   `place_release_offset` (5 mm) above the support, and retreat straight up.
   Cup 2 goes one `cup_diameter + cup_gap` to the right of Cup 1 (`right_sign_x`), and Cup 3 is centred on top of both.
4. Unpicked and placed cups are added to the MoveIt planning scene as cylinders.
5. Any IK, planning or execution failure stops the run with an `ABORTING:` message instead of continuing.

Tunable node parameters (in `main.py`): `cup_height`, `cup_diameter`, `cup_gap`, `gripper_length`,
`grasp_depth`, `transit_clearance`, `place_release_offset`, `offset_x`/`offset_y` (cup tags),
`tape_offset_x`/`tape_offset_y` (tape),
`right_sign_x`, `gripper_yaw_deg`, `allow_joint_fallback_with_cup`.

The detector expects `DICT_5X5_50` tags with IDs 1, 2, and 3, mounted flat on the **top centre** of each cup and facing up. The launch
file sets `marker_length` to 0.0254 m (1 inch). Measure the black square of your printed tags and pass `marker_length:=...` if it differs.
Cups are 68 mm tall and stand upside down: the 67 mm opening is on the table and the 42 mm closed end, with the tag, is on top.
