#!/usr/bin/env bash
# replay_bag.sh: replay ONE bag through the EKF (gyro) and the EKF (no gyro), record both outputs,
# and run analyze_bag.py (+ bias_check.py) on the result.  (Project 2, steps 6e, 7, 8)  Sim NOT running.
# EST = label for the ekf_node build you have installed: v6 (default, old results) or v7 (step 8b, bias state).
#   Usage: ./replay_bag.sh 2              -> reads ~/trex_bags/testA_2, writes ~/trex_bags/testA_2_v6
#          PREFIX=ice ./replay_bag.sh 1   -> reads ~/trex_bags/ice_1,   writes ~/trex_bags/ice_1_v6
#          BIAS=0.01 ./replay_bag.sh 2    -> S3: gyro gets +0.01 rad/s via gyro_bias_injector,
#                                            writes ~/trex_bags/testA_2_bias_v6   (step 8a)
#          EST=v7 BIAS=0.01 ./replay_bag.sh 2   -> same, writes ~/trex_bags/testA_2_bias_v7 (step 8b)
#          EST=v7rw5 EKF_ARGS="-p gyro_bias_rw_std:=0.00001" ./replay_bag.sh 2   -> a parameter variant, own label
set +u
N=${1:?bag number}
PREFIX=${PREFIX:-testA}
BIAS=${BIAS:-}
EST=${EST:-v6}
EKF_ARGS=${EKF_ARGS:-}   # (write decimals, not 1e-5: "1e-5" may be read as text) extra ekf_node params for BOTH filters, e.g. EKF_ARGS="-p gyro_bias_rw_std:=0.00001"
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
set -u
NAME=${PREFIX}_$N
IN=~/trex_bags/$NAME
OUT=~/trex_bags/${NAME}_${EST}
REMAP=()
if [ -n "$BIAS" ]; then OUT=~/trex_bags/${NAME}_bias_${EST}; REMAP=(--remap /imu:=/imu_raw); fi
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

if [ -n "$BIAS" ]; then
  start inject ros2 run trex_eval gyro_bias_injector --ros-args -p bias:=$BIAS
fi
start gyro ros2 run trex_estimation ekf_node --ros-args -r __node:=ekf_${EST} -p use_sim_time:=true -p output_topic:=/trex_est/odom_${EST} -p bias_topic:=/trex_est/bias_${EST} $EKF_ARGS
start nogyro ros2 run trex_estimation ekf_node --ros-args -r __node:=ekf_${EST}nogyro -p use_sim_time:=true -p use_imu:=false -p output_topic:=/trex_est/odom_${EST}nogyro -p bias_topic:=/trex_est/bias_${EST}nogyro $EKF_ARGS
sleep 2
start rec ros2 bag record -o "$OUT" --topics /trex_est/odom_${EST} /trex_est/odom_${EST}nogyro /trex_est/bias_${EST} /trex_cont/odom /imu /ground_truth/odom
REC_PGID=${PGIDS[-1]}
sleep 3     # let the recorder subscribe before playback starts
echo "=== replaying $IN ==="
ros2 bag play "$IN" --clock "${REMAP[@]}" > "$LOGDIR/replay_${NAME}_play.log" 2>&1
sleep 2
stop_rec
cleanup; trap - EXIT
[ -f "$OUT/metadata.yaml" ] || ros2 bag reindex "$OUT" > /dev/null 2>&1   # last resort: rebuild metadata
grep -h "dropped" "$LOGDIR/replay_${NAME}_gyro.log" "$LOGDIR/replay_${NAME}_nogyro.log" || echo "(no dropped messages)"
ICE_FLAG=""; [ -f "$IN/ice_mu.txt" ] && ICE_FLAG="--ice-from $IN"   # draw the ice on the path plot
[ -n "$BIAS" ] && echo "$BIAS" > "$OUT/gyro_bias.txt"   # the TRUE bias, for bias_check.py
python3 ~/ros2_ws/src/trex_eval/scripts/analyze_bag.py "$OUT" $ICE_FLAG > "$OUT/analysis.txt"
python3 ~/ros2_ws/src/trex_eval/scripts/bias_check.py "$OUT" >> "$OUT/analysis.txt" 2>&1
[ -n "$BIAS" ] && grep -h "bias" "$LOGDIR/replay_${NAME}_inject.log" | head -2
echo "=== $NAME (gyro bias: ${BIAS:-none}) ==="
sed -n '/=== Q1 /,/gyro_only/p' "$OUT/analysis.txt"
grep -h "^bias_" "$OUT/analysis.txt" || true
grep -h "ZUPTs so far" "$LOGDIR/replay_${NAME}_gyro.log" | tail -2 || true
