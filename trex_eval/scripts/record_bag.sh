#!/usr/bin/env bash
# record_bag.sh: record ONE drive of the test path into ~/trex_bags/<PREFIX>_<N>  (Project 2, steps 6e + 7)
#   Usage:  ./record_bag.sh 2                                -> ~/trex_bags/testA_2   (nominal, as in step 6e)
#           PREFIX=ice ICE_MU=0.05 ./record_bag.sh 1         -> ~/trex_bags/ice_1     (with the ice patch)
#           PREFIX=split ICE_MU=0.02 ICE_SDF=~/ros2_ws/src/trex_description/models/ice_split.sdf ICE_XYZ="0 0 -0.004" ./record_bag.sh 1
# Starts the sim + trex_diff_drive, (optionally) spawns the ice patch, starts the bag recorder, waits IDLE
# seconds (robot still, like a real start-up), drives the test path at 0.4 m/s, waits until the robot
# has stopped, then shuts everything down so the next bag starts from a clean (0, 0).
set +u
N=${1:?bag number, e.g. 2}
PREFIX=${PREFIX:-testA}   # bag name prefix
ICE_MU=${ICE_MU:-}        # step 7 (S2): friction of the ice patch. Empty = no ice.
IDLE=${IDLE:-10}          # seconds standing still before driving (bag testA_1 had ~40)
ICE_SDF=${ICE_SDF:-$HOME/ros2_ws/src/trex_description/models/ice_patch.sdf}
ICE_XYZ=${ICE_XYZ:-6.0 0.9 -0.004}   # spawn position of the ice model (split strip: "0 0 -0.004")
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
set -u

NAME=${PREFIX}_$N
BAG=~/trex_bags/$NAME
LOGDIR=~/trex_bags/logs; mkdir -p "$LOGDIR"
if [ -e "$BAG" ]; then echo "$BAG already exists: delete it first (rm -rf $BAG)"; exit 1; fi
if [ -n "$ICE_MU" ] && [ ! -f "$ICE_SDF" ]; then echo "ICE_MU is set but $ICE_SDF does not exist"; exit 1; fi
PGIDS=()
start() { local name=$1; shift; setsid "$@" > "$LOGDIR/${NAME}_${name}.log" 2>&1 & PGIDS+=($!); }
cleanup() {
  stop_rec        # the recorder first, BEFORE the sim, so the bag is closed properly
  for g in "${PGIDS[@]}"; do kill -TERM -- -"$g" 2>/dev/null; done
  sleep 6
  for g in "${PGIDS[@]}"; do kill -KILL -- -"$g" 2>/dev/null; done
  pkill -f "gz sim" 2>/dev/null; sleep 2
}
trap cleanup EXIT
REC_PGID=""
stop_rec() {   # stop the recorder ALONE and wait (up to 30 s) until it has written metadata.yaml
  [ -n "$REC_PGID" ] || return 0
  kill -TERM -- -"$REC_PGID" 2>/dev/null   # TERM, not INT: background jobs in a script ignore SIGINT
  for _ in $(seq 60); do kill -0 "$REC_PGID" 2>/dev/null || break; sleep 0.5; done
  REC_PGID=""
}

echo "=== $NAME: starting sim ==="
start sim ros2 launch trex_description sim.launch.py controller:=wheel_vel_cont
timeout 90 ros2 topic echo --once /ground_truth/odom nav_msgs/msg/Odometry > /dev/null 2>&1 || { echo "no ground truth"; exit 1; }

if [ -n "$ICE_MU" ]; then   # step 7: put the ice patch into the running world, with friction ICE_MU
  echo "=== $NAME: spawning ice patch, mu = $ICE_MU ==="
  sed "s/ICE_MU/$ICE_MU/g" "$ICE_SDF" > "/tmp/ice_patch_$ICE_MU.sdf"
  # create IGNORES the <pose> in the file (it uses its own -x -y -z, default 0), so give the pose here.
  read -r IX IY IZ <<< "$ICE_XYZ"
  ros2 run ros_gz_sim create -world empty -file "/tmp/ice_patch_$ICE_MU.sdf" -name ice_patch -x "$IX" -y "$IY" -z "$IZ" \
    > "$LOGDIR/${NAME}_ice.log" 2>&1 || { echo "ice patch spawn FAILED, see $LOGDIR/${NAME}_ice.log"; exit 1; }
fi

start ctrl ros2 run trex_control trex_diff_drive --ros-args -p use_sim_time:=true
timeout 60 ros2 topic echo --once /trex_cont/odom nav_msgs/msg/Odometry > /dev/null 2>&1 || { echo "no /trex_cont/odom"; exit 1; }

echo "=== $NAME: recording, idle ${IDLE}s ==="
start rec ros2 bag record --use-sim-time -o "$BAG" --topics /trex_cont/odom /imu /ground_truth/odom /joint_states
REC_PGID=${PGIDS[-1]}
sleep $((IDLE + 2))

echo "=== $NAME: driving ==="
start follower ros2 run trex_control path_follower --ros-args -p use_sim_time:=true \
  -p speed:=0.4 -p odom_topic:=/trex_cont/odom -p cmd_topic:=/trex_cont/cmd_vel

# Wait for the drive to finish: robot moving, then still for 5 s (truth speed < 1 mm/s). Max 120 s.
python3 - <<'PY'
import rclpy, time
from rclpy.node import Node
from nav_msgs.msg import Odometry
rclpy.init(); n = Node('wait_stop')   # uses message stamps (sim time), so no use_sim_time needed
st = {'moved': False, 'still_since': None}
def cb(m):
    v = abs(m.twist.twist.linear.x); t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    if v > 0.05: st['moved'] = True; st['still_since'] = None
    elif st['moved'] and v < 0.001 and st['still_since'] is None: st['still_since'] = t
    st['t'] = t
n.create_subscription(Odometry, '/ground_truth/odom', cb, 10)
t0 = time.time()
while time.time() - t0 < 120:
    rclpy.spin_once(n, timeout_sec=0.5)
    if st['still_since'] is not None and st['t'] - st['still_since'] > 5.0: break
print('drive finished' if st['still_since'] else 'TIMEOUT waiting for stop')
PY
stop_rec
[ -f "$BAG/metadata.yaml" ] || ros2 bag reindex "$BAG" > /dev/null 2>&1
if [ -n "$ICE_MU" ]; then   # remember which ice this bag drove on (analyze_bag.py draws it from these)
  echo "$ICE_MU" > "$BAG/ice_mu.txt"; echo "$ICE_XYZ" > "$BAG/ice_xyz.txt"; cp "/tmp/ice_patch_$ICE_MU.sdf" "$BAG/ice.sdf"
fi
echo "=== $NAME: done, stopping (bag in $BAG) ==="
