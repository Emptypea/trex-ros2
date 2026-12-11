#!/usr/bin/env bash
# replay_bag.sh: replay ONE bag through EKF v6 (gyro) and v6 (no gyro), record both outputs,
# and run analyze_bag.py on the result.  (Project 2, steps 6e + 7)  The sim must NOT be running.
#   Usage: ./replay_bag.sh 2              -> reads ~/trex_bags/testA_2, writes ~/trex_bags/testA_2_v6
#          PREFIX=ice ./replay_bag.sh 1   -> reads ~/trex_bags/ice_1,   writes ~/trex_bags/ice_1_v6
set +u
N=${1:?bag number}
PREFIX=${PREFIX:-testA}
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
set -u
NAME=${PREFIX}_$N
IN=~/trex_bags/$NAME
OUT=~/trex_bags/${NAME}_v6
LOGDIR=~/trex_bags/logs; mkdir -p "$LOGDIR"
[ -d "$IN" ] || { echo "no bag $IN"; exit 1; }
rm -rf "$OUT"
PGIDS=()
start() { local name=$1; shift; setsid "$@" > "$LOGDIR/replay_${NAME}_${name}.log" 2>&1 & PGIDS+=($!); }
cleanup() {
  stop_rec
  for g in "${PGIDS[@]}"; do kill -TERM -- -"$g" 2>/dev/null; done
  sleep 3
  for g in "${PGIDS[@]}"; do kill -KILL -- -"$g" 2>/dev/null; done
}
trap cleanup EXIT
REC_PGID=""
stop_rec() {   # Ctrl+C the recorder ALONE and wait (up to 30 s) until it has written metadata.yaml
  [ -n "$REC_PGID" ] || return 0
  kill -TERM -- -"$REC_PGID" 2>/dev/null   # TERM, not INT: background jobs in a script ignore SIGINT
  for _ in $(seq 60); do kill -0 "$REC_PGID" 2>/dev/null || break; sleep 0.5; done
  REC_PGID=""
}

start gyro ros2 run trex_estimation ekf_node --ros-args -r __node:=ekf_v6 -p use_sim_time:=true -p output_topic:=/trex_est/odom_v6
start nogyro ros2 run trex_estimation ekf_node --ros-args -r __node:=ekf_v6nogyro -p use_sim_time:=true -p use_imu:=false -p output_topic:=/trex_est/odom_v6nogyro
sleep 2
start rec ros2 bag record -o "$OUT" --topics /trex_est/odom_v6 /trex_est/odom_v6nogyro /trex_cont/odom /imu /ground_truth/odom
REC_PGID=${PGIDS[-1]}
sleep 3     # let the recorder subscribe before playback starts
echo "=== replaying $IN ==="
ros2 bag play "$IN" --clock > "$LOGDIR/replay_${NAME}_play.log" 2>&1
sleep 2
stop_rec
cleanup; trap - EXIT
[ -f "$OUT/metadata.yaml" ] || ros2 bag reindex "$OUT" > /dev/null 2>&1   # last resort: rebuild metadata
grep -h "dropped" "$LOGDIR/replay_${NAME}_gyro.log" "$LOGDIR/replay_${NAME}_nogyro.log" || echo "(no dropped messages)"
ICE_FLAG=""; [ -f "$IN/ice_mu.txt" ] && ICE_FLAG="--ice-from $IN"   # draw the ice on the path plot
python3 ~/ros2_ws/src/trex_eval/scripts/analyze_bag.py "$OUT" $ICE_FLAG > "$OUT/analysis.txt"
echo "=== $NAME ==="
sed -n '/=== Q1 /,/gyro_only/p' "$OUT/analysis.txt"
