#!/usr/bin/env bash
# run_one.sh: ONE graded run, start to finish, in one command (Project 1, step 9).
#
#   Usage:   ./run_one.sh <controller> <speed> <run>
#   Example: ./run_one.sh trex 0.4 1        ./run_one.sh diff_cont 0.6 3
#
# What it does, in order:
#   1. starts the sim with the right ros2_control controller (wheel_vel_cont for trex, diff_cont otherwise)
#   2. waits until Gazebo's ground truth is publishing (trex has spawned)
#   3. for trex only: starts trex_diff_drive (your controller node)
#   4. waits until the controller's odometry is publishing
#   5. starts run_recorder, then path_follower at the given speed
#   6. waits for run_recorder to print its result and exit (max 180 s)
#   7. shuts EVERYTHING down, so the next run starts from a clean (0, 0)
# Logs of every process go to ~/trex_runs/logs/ ; results go to ~/trex_runs/results.csv
set +u   # NOT -u yet: the ROS setup scripts read variables that may be unset
CTRL=${1:?controller: trex or diff_cont}
SPEED=${2:?speed, e.g. 0.4}
RUN=${3:?run number, e.g. 1}

source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
set -u   # from here on, treat unset variables as errors

if [ "$CTRL" = "trex" ]; then
  LAUNCH_CTRL=wheel_vel_cont; ODOM=/trex_cont/odom; CMD=/trex_cont/cmd_vel
elif [ "$CTRL" = "diff_cont" ]; then
  LAUNCH_CTRL=diff_cont; ODOM=/diff_cont/odom; CMD=/diff_cont/cmd_vel
else
  echo "controller must be trex or diff_cont"; exit 1
fi

LABEL="${CTRL}_v${SPEED}_run${RUN}"
LOGDIR=~/trex_runs/logs; mkdir -p "$LOGDIR"
PGIDS=()     # process groups we started, so we can stop each one with all its children

start() {    # start <name> <command...>: run in its own process group, log to a file
  local name=$1; shift
  setsid "$@" > "$LOGDIR/${LABEL}_${name}.log" 2>&1 &
  PGIDS+=($!)
}

cleanup() {
  for g in "${PGIDS[@]}"; do kill -INT -- -"$g" 2>/dev/null; done   # polite Ctrl+C first
  sleep 6
  for g in "${PGIDS[@]}"; do kill -KILL -- -"$g" 2>/dev/null; done  # then force
  pkill -f "gz sim" 2>/dev/null                                      # stray Gazebo processes
  sleep 2
}
trap cleanup EXIT     # runs on normal exit, on errors, and on Ctrl+C

echo "=== $LABEL: starting sim ($LAUNCH_CTRL) ==="
start sim ros2 launch trex_description sim.launch.py controller:=$LAUNCH_CTRL

if ! timeout 90 ros2 topic echo --once /ground_truth/odom nav_msgs/msg/Odometry > /dev/null 2>&1; then
  echo "ground truth never appeared: see $LOGDIR/${LABEL}_sim.log"; exit 1
fi

if [ "$CTRL" = "trex" ]; then
  start ctrl ros2 run trex_control trex_diff_drive --ros-args -p use_sim_time:=true
fi

if ! timeout 60 ros2 topic echo --once "$ODOM" nav_msgs/msg/Odometry > /dev/null 2>&1; then
  echo "$ODOM never appeared: controller didn't start"; exit 1
fi

echo "=== $LABEL: recording ==="
ros2 run trex_eval run_recorder --ros-args -p use_sim_time:=true \
  -p controller:=$CTRL -p speed:=$SPEED -p run:=$RUN -p odom_topic:=$ODOM \
  > "$LOGDIR/${LABEL}_recorder.log" 2>&1 &
REC=$!
sleep 2       # let the recorder subscribe before the robot moves

start follower ros2 run trex_control path_follower --ros-args -p use_sim_time:=true \
  -p speed:=$SPEED -p odom_topic:=$ODOM -p cmd_topic:=$CMD

# Wait for the recorder to finish on its own; give up after 180 s.
for _ in $(seq 180); do
  kill -0 $REC 2>/dev/null || break
  sleep 1
done
if kill -0 $REC 2>/dev/null; then
  echo "TIMEOUT: recorder didn't finish in 180 s"; kill -INT $REC; exit 1
fi

# Show the recorder's verdict block.
grep -A6 "=== $LABEL ===" "$LOGDIR/${LABEL}_recorder.log" | sed 's/^\[INFO\][^:]*: //'
