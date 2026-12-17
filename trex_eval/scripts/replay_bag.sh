#!/usr/bin/env bash
# replay_bag.sh: replay ONE bag through the EKF (gyro) and the EKF (no gyro), record both outputs,
# and run analyze_bag.py (+ bias_check.py, + jump_check.py) on the result.  (Project 2, steps 6e, 7, 8, 9, 12, 13)  Sim NOT running.
# EST = label for the ekf_node build you have installed: v6 (default, old results) or v7 (step 8b, bias state).
#   Usage: ./replay_bag.sh 2              -> reads ~/trex_bags/testA_2, writes ~/trex_bags/testA_2_v6
#          PREFIX=ice ./replay_bag.sh 1   -> reads ~/trex_bags/ice_1,   writes ~/trex_bags/ice_1_v6
#          BIAS=0.01 ./replay_bag.sh 2    -> S3: gyro gets +0.01 rad/s via gyro_bias_injector,
#                                            writes ~/trex_bags/testA_2_bias_v6   (step 8a)
#          EST=v7 BIAS=0.01 ./replay_bag.sh 2   -> same, writes ~/trex_bags/testA_2_bias_v7 (step 8b)
#          EST=v7rw5 EKF_ARGS="-p gyro_bias_rw_std:=0.00001" ./replay_bag.sh 2   -> a parameter variant, own label
#          EST=v7 DROP=curve ./replay_bag.sh 2   -> S4 (step 9): 2 s gyro gap ending at the hump top (x = 6 m),
#                                     writes ~/trex_bags/testA_2_dropcurve_v7. DROP=stop: gap ends 0.5 s after the stop.
#             Runs THREE filters: ekf_<EST> (gyro with the gap), ekf_<EST>ref (same gyro, no gap), ekf_<EST>nogyro.
#             Both gyro feeds go through your gyro_dropout node (the ref copy with drop_len 0.0), so they take the same path.
#             BIAS and DROP can't be combined.
#          EST=v83 RL=1 ./replay_bag.sh 2   -> step 12: ALSO runs robot_localization (node ekf_rl) in the SAME playback,
#             fed by odom_cov_relay (same sigmas as v8.3) + a static TF base_footprint -> imu_link.
#             Output /trex_est/odom_rl, so analyze_bag.py reports it as 'ekf_rl'. Writes ~/trex_bags/testA_2_v83rl.
#             RL combines with BIAS or DROP (r_l then sees the same faulted gyro). Config: RL_YAML (default below).
#          EST=v83 RL=1 RL_AX=1 ./replay_bag.sh 2   -> also a SECOND r_l node (ekf_rlax, + accel x, RL_AX_YAML) in the same
#             playback, out /trex_est/odom_rlax. Reported only: the graded ekf_rl is unchanged by it.
#          EST=v83 UKF=1 ./replay_bag.sh 2  -> step 13: ALSO runs your UKF (ekf_node -p filter:=ukf, node ekf_<EST>ukf) in the SAME
#             playback, with the same EKF_ARGS. Out /trex_est/odom_<EST>ukf, so analyze_bag.py reports it as 'ekf_<EST>ukf'.
#             Writes ~/trex_bags/testA_2_v83ukf. Combines with BIAS (S3, reported). Not with RL or DROP (keeps step 13 simple).
set +u
N=${1:?bag number}
PREFIX=${PREFIX:-testA}
BIAS=${BIAS:-}
EST=${EST:-v6}
DROP=${DROP:-}
RL=${RL:-}
RL_YAML=${RL_YAML:-$HOME/ros2_ws/src/trex_eval/config/rl_v83.yaml}
RL_AX=${RL_AX:-}
UKF=${UKF:-}
RL_AX_YAML=${RL_AX_YAML:-$HOME/ros2_ws/src/trex_eval/config/rl_v83_ax.yaml}
EKF_ARGS=${EKF_ARGS:-}   # (write decimals, not 1e-5: "1e-5" may be read as text) extra ekf_node params for BOTH filters, e.g. EKF_ARGS="-p gyro_bias_rw_std:=0.00001"
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
set -u
NAME=${PREFIX}_$N
IN=~/trex_bags/$NAME
OUT=~/trex_bags/${NAME}_${EST}
REMAP=()
if [ -n "$BIAS" ]; then OUT=~/trex_bags/${NAME}_bias_${EST}; REMAP=(--remap /imu:=/imu_raw); fi
if [ -n "$DROP" ]; then
  [ -z "$BIAS" ] || { echo "BIAS and DROP can't be combined"; exit 1; }
  case "$DROP" in curve|stop) ;; *) echo "DROP must be curve or stop"; exit 1 ;; esac
  OUT=~/trex_bags/${NAME}_drop${DROP}_${EST}; REMAP=(--remap /imu:=/imu_raw)
fi
if [ -n "$RL" ]; then
  OUT=${OUT}rl
  [ -f "$RL_YAML" ] || { echo "RL=1 but no $RL_YAML"; exit 1; }
  [ -z "$RL_AX" ] || [ -f "$RL_AX_YAML" ] || { echo "RL_AX=1 but no $RL_AX_YAML"; exit 1; }
fi
if [ -n "$UKF" ]; then
  [ -z "$RL" ] && [ -z "$DROP" ] || { echo "UKF=1 can't be combined with RL or DROP"; exit 1; }
  OUT=${OUT}ukf
fi
LOGDIR=~/trex_bags/logs; mkdir -p "$LOGDIR"
[ -d "$IN" ] || { echo "no bag $IN"; exit 1; }
rm -rf "$OUT"
SCRIPTS=~/ros2_ws/src/trex_eval/scripts
if [ -n "$DROP" ]; then   # when to cut the gyro, from the recorded bag (truth x = 6 m, or the stop)
  read -r DROP_START DROP_LEN DROP_PLACE T_R < <(python3 $SCRIPTS/dropout_times.py "$IN" "$DROP") \
    || { echo "dropout_times.py failed"; exit 1; }
  echo "gyro gap [$DROP_START, $T_R) s ($DROP_PLACE)"
fi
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
if [ -n "$DROP" ]; then
  start drop ros2 run trex_eval gyro_dropout --ros-args -r __node:=gyro_dropout -p drop_start:=$DROP_START -p drop_len:=$DROP_LEN
  start dropref ros2 run trex_eval gyro_dropout --ros-args -r __node:=gyro_dropout_ref -p drop_start:=$DROP_START -p drop_len:=0.0 -p out_topic:=/imu_ref
  start ref ros2 run trex_estimation ekf_node --ros-args -r __node:=ekf_${EST}ref -p use_sim_time:=true -p imu_topic:=/imu_ref -p output_topic:=/trex_est/odom_${EST}ref -p bias_topic:=/trex_est/bias_${EST}ref $EKF_ARGS
fi
start gyro ros2 run trex_estimation ekf_node --ros-args -r __node:=ekf_${EST} -p use_sim_time:=true -p output_topic:=/trex_est/odom_${EST} -p bias_topic:=/trex_est/bias_${EST} $EKF_ARGS
start nogyro ros2 run trex_estimation ekf_node --ros-args -r __node:=ekf_${EST}nogyro -p use_sim_time:=true -p use_imu:=false -p output_topic:=/trex_est/odom_${EST}nogyro -p bias_topic:=/trex_est/bias_${EST}nogyro $EKF_ARGS
if [ -n "$RL" ]; then   # step 12: robot_localization on the same playback
  start rltf ros2 run tf2_ros static_transform_publisher --z 0.125 --frame-id base_footprint --child-frame-id imu_link
  start rlcov ros2 run trex_eval odom_cov_relay --ros-args -p use_sim_time:=true
  start rl ros2 run robot_localization ekf_node --ros-args -r __node:=ekf_rl -r odometry/filtered:=/trex_est/odom_rl --params-file "$RL_YAML" -p use_sim_time:=true
  [ -n "$RL_AX" ] && start rlax ros2 run robot_localization ekf_node --ros-args -r __node:=ekf_rlax -r odometry/filtered:=/trex_est/odom_rlax --params-file "$RL_AX_YAML" -p use_sim_time:=true
fi
if [ -n "$UKF" ]; then   # step 13: the UKF on the same playback, same parameters as ekf_<EST>
  start ukf ros2 run trex_estimation ekf_node --ros-args -r __node:=ekf_${EST}ukf -p use_sim_time:=true -p filter:=ukf -p output_topic:=/trex_est/odom_${EST}ukf -p bias_topic:=/trex_est/bias_${EST}ukf $EKF_ARGS
fi
sleep 2
EXTRA=(); [ -n "$DROP" ] && EXTRA=(/trex_est/odom_${EST}ref /trex_est/bias_${EST}ref)
[ -n "$RL" ] && EXTRA+=(/trex_est/odom_rl)
[ -n "$RL" ] && [ -n "$RL_AX" ] && EXTRA+=(/trex_est/odom_rlax)
[ -n "$UKF" ] && EXTRA+=(/trex_est/odom_${EST}ukf /trex_est/bias_${EST}ukf)
start rec ros2 bag record -o "$OUT" --topics /trex_est/odom_${EST} /trex_est/odom_${EST}nogyro /trex_est/bias_${EST} /trex_cont/odom /imu /ground_truth/odom "${EXTRA[@]}"
REC_PGID=${PGIDS[-1]}
sleep 3     # let the recorder subscribe before playback starts
echo "=== replaying $IN ==="
ros2 bag play "$IN" --clock "${REMAP[@]}" > "$LOGDIR/replay_${NAME}_play.log" 2>&1
sleep 2
stop_rec
cleanup; trap - EXIT
[ -f "$OUT/metadata.yaml" ] || ros2 bag reindex "$OUT" > /dev/null 2>&1   # last resort: rebuild metadata
grep -h "dropped" "$LOGDIR/replay_${NAME}_gyro.log" "$LOGDIR/replay_${NAME}_nogyro.log" || echo "(no dropped messages)"
[ -n "$DROP" ] && { grep -h "dropped" "$LOGDIR/replay_${NAME}_drop.log" || echo "WARNING: gyro_dropout logged no gap"; }
ICE_FLAG=""; [ -f "$IN/ice_mu.txt" ] && ICE_FLAG="--ice-from $IN"   # draw the ice on the path plot
[ -n "$BIAS" ] && echo "$BIAS" > "$OUT/gyro_bias.txt"   # the TRUE bias, for bias_check.py
[ -n "$DROP" ] && echo "$DROP_START $DROP_LEN $DROP_PLACE $T_R" > "$OUT/dropout.txt"   # for jump_check.py
python3 $SCRIPTS/analyze_bag.py "$OUT" $ICE_FLAG > "$OUT/analysis.txt"
python3 $SCRIPTS/bias_check.py "$OUT" >> "$OUT/analysis.txt" 2>&1
[ -n "$DROP" ] && python3 $SCRIPTS/jump_check.py "$OUT" > "$OUT/s4.txt" 2>&1
[ -n "$BIAS" ] && grep -h "bias" "$LOGDIR/replay_${NAME}_inject.log" | head -2
if [ -n "$UKF" ]; then   # step 13: did the node really run the UKF, and did it ever fall back to the EKF predict?
  grep -h -m1 "filter:" "$LOGDIR/replay_${NAME}_ukf.log" || echo "WARNING: the UKF node logged no 'filter:' line (old build?)"
  grep -h "Cholesky fallbacks" "$LOGDIR/replay_${NAME}_ukf.log" | tail -1 || true
fi
[ -n "$RL" ] && { grep -h -i -m3 "warn\|error" "$LOGDIR/replay_${NAME}_rl.log" || echo "(robot_localization: no warnings)"; }
echo "=== $NAME (gyro bias: ${BIAS:-none}, gyro gap: ${DROP:-none}, robot_localization: ${RL:+on}, UKF: ${UKF:+on}) ==="
sed -n '/=== Q1 /,/gyro_only/p' "$OUT/analysis.txt"
grep -h "^bias_" "$OUT/analysis.txt" || true
grep -h "ZUPTs so far" "$LOGDIR/replay_${NAME}_gyro.log" | tail -2 || true
[ -n "$DROP" ] && sed -n '/=== S4 /,/^rule:/p' "$OUT/s4.txt" || true
