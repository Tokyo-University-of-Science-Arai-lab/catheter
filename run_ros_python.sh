#!/bin/bash

PROJECT=/home/catheter/pro_book/pro_hand_book_python-tracking-test

source /opt/ros/humble/setup.bash
source "$PROJECT/ros2_ws/install/setup.bash"

export ROS_DOMAIN_ID=20
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

exec "$PROJECT/.pro_hand_book_fixed/bin/python" "$@"
