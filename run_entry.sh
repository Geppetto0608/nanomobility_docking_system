#!/bin/bash
# Elevator entry (door OPEN, robot docked in front). Extra args are ROS params, e.g.:
#   ./run_entry.sh _dry_run:=true     # measure cabin only, show in RViz (/docking/cabin), no motion
#   ./run_entry.sh                    # waits for ENTER, then drives in
DIR=$(cd "$(dirname "$0")" && pwd)
source /opt/ros/noetic/setup.bash; source ~/catkin_ws/devel/setup.bash
rosparam delete /elevator_entry 2>/dev/null
exec python3 "$DIR/scripts/elevator_entry.py" __name:=elevator_entry "$@"
