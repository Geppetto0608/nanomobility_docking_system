#!/bin/bash
# Docking controller. Extra args are passed as ROS params, e.g.:
#   ./run_docking.sh _dry_run:=true        # plan only, never moves
#   ./run_docking.sh                       # waits for ENTER, then moves
#   ./run_docking.sh _goal_offset:=-0.5    # stop 0.5 m before the pillar line (door closed)
DIR=$(cd "$(dirname "$0")" && pwd)
source /opt/ros/noetic/setup.bash; source ~/catkin_ws/devel/setup.bash
rosparam delete /docking_controller 2>/dev/null  # drop params left over from earlier runs (e.g. _dry_run:=true)
exec python3 "$DIR/scripts/docking_controller.py" __name:=docking_controller "$@"
