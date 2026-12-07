#!/bin/bash
# Perception only (no motion). Requires: roscore, airy (lidars), launch/scan_2d.launch
DIR=$(cd "$(dirname "$0")" && pwd)
source /opt/ros/noetic/setup.bash; source ~/catkin_ws/devel/setup.bash
rosparam delete /pillar_detector 2>/dev/null  # drop params left over from earlier runs (e.g. _dry_run:=true)
python3 "$DIR/scripts/pillar_detector.py" __name:=pillar_detector &
PID=$!
rviz -d "$DIR/rviz/docking.rviz" __name:=docking_rviz
kill $PID
