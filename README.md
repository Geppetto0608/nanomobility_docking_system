# Elevator docking system

The robot finds the pillars on both sides of the elevator in the 2D LiDAR scan.
It takes the center between them and the line through the center that is perpendicular to the pillar line.
Then it moves in this order:
**turn toward P_start, drive straight → turn toward P_goal, drive straight.**

## How to run (one terminal each)
| # | Command | Purpose |
|---|---|---|
| 1 | `roscore` | |
| 2 | `airy` | 2 lidars + IMU (myahrs) + rviz |
| 3 | `rosrun base_model uart_nano.py` | low-level controller (receives /cmd_vel) |
| 4 | `rosrun base_model wheel_cmd_nano.py` | /cmd_vel_pri → /cmd_vel (obstacle stop) |
| 5 | `roslaunch ~/docking_system/launch/scan_2d.launch` | /rslidar_points → /scan_rs_raw |
| 6 | `~/docking_system/run_pillar_detect.sh` | pillar detection + docking RViz |
| 7 | `~/docking_system/run_docking.sh _dry_run:=true` | **check the plan only** (no motion) |
| 8 | `~/docking_system/run_docking.sh` | **real run**: press ENTER after checking the plan |

- Door closed (test): `~/docking_system/run_docking.sh _goal_offset:=-0.5` stops 0.5 m before the pillar line.
- Emergency stop: **Ctrl+C** in the docking terminal. uart_nano stops on its own 0.2 s after commands stop.

## Movement (scripts/docking_controller.py)
1. LOCK: average 10 detections and **remember** P_start and P_goal. The gyro bias is measured while standing still.
2. TURN_START: turn toward the remembered P_start (gyro).
3. DRIVE_START: follow the line to P_start (gyro + velocity integration; the lidar is not used).
4. TURN_GOAL: turn toward the remembered P_goal (gyro).
5. REDETECT: stop, then detect the elevator again and redefine the targets. Abort if they jump by more than 0.30 m.
6. ALIGN: **90° to the pillar line.** Stand still → measure the perpendicular direction with the lidar → turn that angle with the gyro, and repeat until within 2°.
7. LAT_TURN / LAT_DRIVE / LAT_RETURN: if the lateral offset to the center line is > 3 cm: turn 90°, drive the offset, turn back, then ALIGN again (max 2 times).
8. DRIVE_GOAL: **follow the center line** (P_start→P_goal) straight to P_goal. Angular velocity = k_head·heading error − k_ct·cross-track error.
9. (FINAL_ALIGN, off by default), DONE.

Pose estimate (**/odom is not used**):
- Heading: **integrated IMU gyro z** (bias measured at standstill, `gyro_scale` 1.07). The fused /imu/data orientation reported only about 1/3 of the real rotation (magnetometer disturbed indoors), so it is not used.
- Position: integrate our own velocity command along the heading. In DRIVE_GOAL it is corrected with lidar detections of P_goal, but only while more than 1.0 m from the pillar line (`corr_min_dist`); closer than that the detection is unstable.
- Why /odom is not used: its yaw comes from `wheel_data[7]` (the same field published as battery), and the messages arrive in bursts with gaps of several seconds.

## Safety
- Never moves until ENTER is pressed (`_auto_start:=true` skips this).
- While driving, if 3 or more points are inside the box `robot_front`~`robot_front+stop_dist` (default 0.45~0.57 m), width ±0.36 m, it pauses. If the path does not clear in 10 s, it aborts.
- Aborts if the turn error grows (sign problem), if the IMU shows no rotation for 4 s, if the lidar shows no translation for 4 s, or if the IMU data is stale.

## Main parameters (`_name:=value`)
| param | default | meaning |
|---|---|---|
| v_max / v_goal_max | 0.10 / 0.07 | straight speed [m/s] (to P_start / to P_goal) |
| w_max / w_min | 0.20 / 0.06 | turn speed [rad/s] |
| goal_offset | 0.0 | P_goal shift along the perpendicular [m] (− = stop in front) |
| robot_front / robot_half_width | 0.45 / 0.36 | robot footprint for the obstacle box (**measure and set**) |
| stop_dist | 0.12 | obstacle stop distance in front of the bumper |
| refine_at_start | true | re-detect after turning at P_start |
| track_goal | true | lidar position correction on the final straight |
| cmd_topic | /cmd_vel_pri | command topic |

Detector parameters (P_start distance, etc.): `scripts/pillar_detector.py` `~start_dist` (1.2 m), `~goal_dist` (0.0).

## Elevator entry (door open → stop at the cabin center): scripts/elevator_entry.py
Prerequisite: docking is finished (robot in front of the elevator) and the **door is open**.
```bash
~/docking_system/run_entry.sh _dry_run:=true   # measure the cabin only, show it in RViz (/docking/cabin)
~/docking_system/run_entry.sh                  # ENTER to start → drive in
```
Cabin perception (`scripts/cabin_perception.py`): back wall (longest wall ahead, roughly perpendicular to the cabin axis), landing front wall (pillar faces), and side walls (lines parallel to the axis, wider than the opening).
1. C_MEASURE: stand still and measure. Inside depth = back wall − (front wall + jamb depth 0.30). Refuse if depth < 1.0 m (door closed).
2. C_ALIGN: perpendicular to the back wall (stand still → measure with lidar → gyro turn, repeated).
3. C_ENTER: follow the cabin axis straight in. Stop when the **live lidar back-wall distance** = inside depth/2 (stopping early by speed × 0.8 s).
4. C_SIDE: inside, measure the left and right side walls. If the cabin center is offset by > 5 cm: turn 90° → drive the offset → turn back (LAT_*).
5. C_FINAL: align perpendicular to the back wall again.
6. C_APPROACH: drive straight until the **robot center is `stop_back_dist` (0.50 m) from the back wall** → C_FINAL again (small angles only) → DONE.
   (The lateral fix and 90° turns happen at the center depth, where there is room to turn: the corner turning radius is about 0.58 m.)

| param | default | meaning |
|---|---|---|
| jamb_depth | 0.30 | landing front wall face → inside of the cabin (measured) |
| stop_back_dist | 0.50 | final stop: robot center to back wall [m]. Refused if < robot_front + 0.03 |
| center_depth_bias | 0.0 | intermediate stop (lateral fix point): + = deeper than the geometric center |
| enter_speed | 0.07 | entry speed [m/s] |
| lateral_tol | 0.05 | lateral fix threshold inside [m] |
| stop_lead | 0.8 | stop early to compensate the base lag [s] |
| obstacle_check | false | forward obstacle box (off by default: reflections around the doorway kept triggering it). The door-closing check (ahead much nearer than the expected back wall → stop) stays on |

Simulation: `prototype/fake_cabin.py` (raycast lidar with the real elevator geometry; run on a separate master).
# nanomobility_docking_system
