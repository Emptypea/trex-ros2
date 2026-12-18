# trex: a differential-drive robot with its own controller and path follower

**ROS 2 Jazzy · Gazebo Harmonic · ros2_control · Python · C++ (Eigen, GoogleTest)**

![trex following the test path - animated](docs/trex_path_animated.gif)
*Animation of the recorded Gazebo ground truth (0.6 m/s, my controller).*

![trex in Gazebo(screen recording)](docs/trex_path.gif)
*Screen recording of the same path in Gazebo.*

I built a simulated two-wheeled robot, wrote my own diff-drive controller (kinematics and wheel odometry) and a pure-pursuit path follower, then benchmarked it against the stock `diff_drive_controller` from ros2_controllers, graded against Gazebo's ground truth.

**Result:** across 24 runs (2 controllers × 3 speeds × 4 runs), every run met all four targets. My controller **matched** the stock one: tracking RMS 0.87–1.31 cm, worst deviation ≤ 3.14 cm, odometry drift ≤ 0.13 %, final position error ≤ 2.31 cm.

**Project 2:** my own C++ EKF (and a UKF to check it) on the same robot, fusing wheel odometry with a simulated IMU, tested on recorded drives with injected faults. On a split-friction ice test it ends 2.6 cm off where wheel odometry ends 10.4 cm and 45° off; against the standard `robot_localization` package it wins or ties on every pre-set measure. Details in [Project 2](#project-2-state-estimation-ekf-and-ukf).

---

## How it fits together

```mermaid
flowchart LR
    F["path_follower<br/>pure pursuit, 50 Hz"] -- "TwistStamped<br/>/trex_cont/cmd_vel" --> C["trex_diff_drive<br/>inverse kinematics + odometry"]
    C -- "wheel speeds<br/>/wheel_vel_cont/commands" --> W["wheel_vel_cont<br/>ros2_control"]
    W --> G[("Gazebo<br/>wheels")]
    G -- "/joint_states" --> C
    C -- "/trex_cont/odom + TF" --> F
    G -- "/ground_truth/odom" --> R["run_recorder<br/>grading only"]
    C -- "/trex_cont/odom" --> R
```

The follower steers using the controller's **own odometry**, like a real robot would. Gazebo's ground truth is used **only for grading**. Swapping in the stock controller only changes two topic names (the follower's `odom_topic` and `cmd_topic` parameters).

## Packages

| Package | What's in it |
| --- | --- |
| `trex_description` | URDF/xacro model, Gazebo launch, ros2_control config, ground-truth odometry plugin |
| `trex_control` | `trex_diff_drive`: my controller (cmd_vel → wheel speeds; wheel angles → odometry + TF). `path_follower`: pure pursuit |
| `trex_eval` | `run_recorder`: grades one run against ground truth. `drift_monitor`: live odometry vs truth. Fault injectors `gyro_bias_injector` and `gyro_dropout`, `odom_cov_relay` for robot_localization. `scripts/`: one-command runs, the full benchmark, plots, rosbag record/replay and the Project 2 checks (`analyze_bag.py`, `nees_check.py`, `rl_compare.py`, `ukf_compare.py`) |
| `trex_estimation` | My EKF and UKF (C++, Eigen, GoogleTest) fusing wheel odometry and a simulated IMU; `ekf_node` publishes `/trex_est/odom` (`-p filter:=ukf` for the UKF) |

## The math

Notation: v = forward speed (m/s), ω = turn rate of the robot (rad/s), r = wheel radius = 0.05 m, L = wheel separation = 0.30 m, φ̇_L and φ̇_R = left and right wheel speeds (rad/s), φ_L and φ_R = wheel angles (rad).

Inverse kinematics (robot command → wheel speeds):  
`φ̇_L = (v − ω·L/2) / r`, `φ̇_R = (v + ω·L/2) / r`

Example: spinning in place at ω = 1 rad/s gives φ̇_L = −3 rad/s, φ̇_R = +3 rad/s.

Odometry from wheel-angle changes, with a midpoint heading update:  
`Δs = r(Δφ_R + Δφ_L)/2`, `Δθ = r(Δφ_R − Δφ_L)/L`, `x += Δs·cos(θ + Δθ/2)`, `y += Δs·sin(θ + Δθ/2)`, then `θ += Δθ`

Pure pursuit: pick the path point about L_d = 0.5 m ahead, rotate it into the robot frame (dx, dy = point minus robot position, θ = heading), then steer along the circular arc through it:  
`x_r = dx·cos θ + dy·sin θ`, `y_r = −dx·sin θ + dy·cos θ`, `ω = 2·v·y_r / (x_r² + y_r²)`

The denominator is the squared distance to the point, which is about L_d² (the textbook form is ω = 2·v·y_r / L_d²).

## Benchmark

**Test path:** 4 m straight, then one cosine wave 1 m high: `y = 0.5(1 − cos(2π(x−4)/4))`, ending at (8, 0), about 8.56 m in total.

**Targets (set before any runs):** tracking RMS < 3 cm, tracking max < 8 cm, end error < 5 cm, odometry error < 0.3 % of distance.

**Tie rule (also set before seeing results):** differences < 2 mm, or < 0.02 percentage points of odometry, count as a tie.

Means of 4 runs (worst run in brackets):

| Speed | Controller | Tracking RMS (cm) | Tracking max (cm) | End error (cm) | Odometry error (%) | Passed |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2 m/s | trex (mine) | 1.31 (1.31) | 2.64 (2.64) | 1.86 (2.06) | 0.014 (0.014) | 4/4 |
| 0.2 m/s | diff_cont (stock) | 1.33 (1.34) | 2.66 (2.67) | 2.04 (2.21) | 0.014 (0.014) | 4/4 |
| 0.4 m/s | trex (mine) | 1.05 (1.05) | 2.75 (2.75) | 1.44 (1.84) | 0.057 (0.057) | 4/4 |
| 0.4 m/s | diff_cont (stock) | 1.08 (1.09) | 2.79 (2.79) | 1.35 (1.74) | 0.057 (0.057) | 4/4 |
| 0.6 m/s | trex (mine) | 0.87 (0.88) | 3.02 (3.02) | 0.66 (0.70) | 0.129 (0.129) | 4/4 |
| 0.6 m/s | diff_cont (stock) | 0.92 (0.94) | 3.11 (3.14) | 1.54 (2.31) | 0.131 (0.132) | 4/4 |

![Path overlay](trex_eval/results/path_overlay.png)
![Tracking error along the path](trex_eval/results/error_along_path.png)
![Tracking RMS by speed](trex_eval/results/rms_by_speed.png)

## What I found

1. **Tie on tracking and odometry.** Mine is lower in every tracking cell, but by 0.2–1 mm, below the tie line. That's expected: both controllers run the same kinematics and follow the same commands.
2. **Odometry error grows with speed squared** (0.014 → 0.057 → 0.129 % for 1× → 2× → 3× speed, roughly 1 : 4 : 9). That is consistent with wheel slip driven by sideways acceleration (v²·κ) in the curves, though I haven't isolated the cause.
3. **The end-error gap at 0.6 m/s isn't better control.** I tested my first guess, odometry publish rate (mine 100 Hz vs diff_cont 50 Hz). At 100 Hz diff_cont's end error became consistent (2.19–2.22 cm, where at 50 Hz it scattered with a worst run of 2.31 cm) but did **not** close the gap. My current explanation: the follower stops up to 3 cm short by design, and my pipeline has one extra node between the follower and the wheels, so trex reacts a little later, coasts slightly further and lands nearer the goal. This is a hypothesis: I haven't measured the latency, and the gap only appears at 0.6 m/s (at 0.4 m/s diff_cont is actually 0.09 cm closer).
4. **A sim bug worth knowing:** flat cylinder wheel collisions touched the ground at their rims, making the effective wheel separation 0.27 m instead of 0.30 m and giving an **11 % rotation error**. Sphere collisions fixed it (heading drift < 0.5°).
5. Gazebo was nearly **deterministic**: in every cell the worst run's tracking RMS is within 0.02 cm of the mean. The end error flipped between two values exactly one control tick apart (0.4 m/s × 20 ms = 8 mm).

## Project 2: state estimation (EKF and UKF)

**Question:** wheel odometry is great on a grippy floor and wrong whenever a wheel slips. Can a filter that also uses the IMU (gyro + accelerometer) stay right when the floor or the sensors misbehave, and does it know how wrong it is?

### The filter

`ekf_node` runs a 6-state EKF: x, y, heading θ, speed v, turn rate ω and gyro bias b. It predicts with the unicycle model every odometry interval and updates with the wheels' v and ω and the gyro's ω (modelled as ω + b). Three additions came out of the tests below:

- **ZUPT (zero-velocity update):** when the wheels say the robot is still, add "ω = 0" as a pseudo-measurement. That stops heading drift while parked and is what lets the filter learn the gyro bias.
- **Slip detector:** if the gyro and the wheels disagree on the turn rate by more than 0.15 rad/s, or the wheel speed jumps more than 0.15 m/s in one step, stop trusting the wheels and predict speed from the accelerometer (v += a_x·dt).
- **Timestamp-ordered messages:** odometry and IMU are buffered 30 ms and processed in stamp order.

The UKF (`ukf.cpp`) inherits the EKF and replaces only the predict step with sigma points (κ = 3 − n). Every measurement is linear in the state, so the updates are shared.

### How it was tested

I drove the Project 1 test path at 0.4 m/s once per bag and recorded wheel odometry, IMU and ground truth (`record_bag.sh`): `testA_1..4` on a normal floor, `split_1..4` with a strip of ice (μ = 0.02) under the left wheel only. Every filter version is then replayed against the **same** bags (`replay_bag.sh`), often several filters in one playback, so a difference between them comes from the code, not the drive. Faults are added during replay by small nodes: `gyro_bias_injector` (+0.01 rad/s) and `gyro_dropout` (2 s gap).

The pass rule for each step was written down **before** the run. Fails are recorded, not re-tuned until they pass.

### Results

| Test | Question | Result |
| --- | --- | --- |
| S2 ice (v6) | Does the EKF beat the wheels on ice? | **FAIL.** Heading 0.15° RMS vs 16.9° for wheels, but position 11.3 vs 10.4 cm: the body slid ~11 cm while the wheels read 0, and nothing in wheels + gyro measures that |
| S3 gyro bias (v7.1) | Does a +0.01 rad/s gyro bias break it? | **PASS** after adding the bias state. Without it: 21° heading and 1.76 m position error. With it: bias learned to 0.00994 rad/s within 10 s |
| S4 gyro dropout | Does the pose jump when a 2 s gyro gap ends? | **PASS**, 8/8: jump < 0.1 cm and 0.03° (limit 1 cm, 0.1°). A deliberately broken build jumped 48.8°, so the test can fail |
| S2b ice fix (v8.3) | Does the slip detector + accelerometer fix the ice? | **Mixed, recorded as FAIL.** Ice end error 15.1 cm (v7.1) → **2.3 cm** (wheels 10.4), but clean bag 1 went 1.40 → 1.80 cm, past its 1.49 cm limit. Kept on: a few mm worse on clean drives for ~13 cm better on ice |
| NEES (step 11) | Is the filter honest about its own error? | **FAIL.** 4-bag mean 5.93 vs the 95 % band [1.10, 5.83], 57 % of samples in band (90 % needed). Mildly overconfident; the excess grows over the drive, in heading and the position–heading cross terms |
| vs robot_localization (step 12) | Is it at least as good as the standard package? | **PASS.** End error 1.42 vs 3.01 cm on clean drives (ZUPT), 2.57 vs 10.62 cm on ice (slip detector), heading tie or better. With a gyro bias: cm-level vs 1.7–3.9 m |
| UKF (step 13) | Does a UKF beat the EKF here? | **PASS (tie, as predicted).** 4-bag means within 0.18 cm and 0.02°, 0 Cholesky fallbacks. NEES 5.945, same as the EKF |

robot_localization ran in the same playback with v8.3's sensor noise values (via `odom_cov_relay`) and its default process noise; v8.3's own settings were tuned on these bags. Tie lines for steps 12 and 13: 0.20 cm and 0.10°, graded on the mean of 4 bags.

### What I found

1. **What the sensors can see decides what the filter can fix.** The gyro fixes heading on ice. A slide while the wheels read zero is invisible to wheels + gyro, so no Q or R tuning could fix S2; it took a new sensor input (the accelerometer) and logic to know when to use it.
2. **A small unmodelled error in a trusted sensor wrecks everything downstream.** The 0.01 rad/s gyro bias turned into 1.76 m. The fix was to estimate it as a state and give the filter a second view of the turn rate (ZUPT while parked, wheels while driving).
3. **Check the time series, not just the end.** v8's end error looked good (1.16 cm) while the error peaked at 20 cm mid-slide. v8.1 and v8.2 fixed the cause.
4. **The filter is overconfident, and it is a model problem, not a linearisation one.** NEES grows over the drive in heading and in the x–θ / y–θ cross terms. The UKF gives the same NEES, so the cause is a systematic heading error modelled as white noise. Planned fix before fusing GPS or visual odometry: inflate heading process noise or add a systematic-error state, then re-check NEES.
5. **The UKF ties because trex's model is nearly linear at its uncertainty.** At 0.1° heading uncertainty the EKF's linearisation error is about d·σθ²/2 ≈ 0.01 mm over the 8 m drive. A unit test with 30° uncertainty shows where the UKF does win (1 cm vs 13 cm against Monte Carlo). So I keep the simpler EKF; the UKF earns its place once a nonlinear sensor (a bearing to a landmark) is added.
6. **Replays are not perfectly repeatable.** The same filter on the same bag moved up to ~0.5 cm between replays (likely message timing under laptop load, not proven). That is why steps 12 and 13 grade on 4-bag means and run the compared filters in one playback.

**Limits:** all bags come from one simulated path, and Gazebo is nearly deterministic, so 4 bags are close to one drive with fresh sensor noise. Claims hold "on these drives", not in general.

### Run it

```bash
# build and run the filter tests
cd ~/ros2_ws && colcon build --packages-select trex_estimation trex_eval && source install/setup.bash
colcon test --packages-select trex_estimation && colcon test-result --verbose

# record a drive (starts the sim, drives the path, stops)
cd ~/ros2_ws/src/trex_eval/scripts
./record_bag.sh 1
PREFIX=split ICE_MU=0.02 ICE_SDF=~/ros2_ws/src/trex_description/models/ice_split.sdf ICE_XYZ="0 0 -0.004" ./record_bag.sh 1

# replay through the filters (no sim needed) and compare
EST=v83 ./replay_bag.sh 1                     # EKF + no-gyro EKF + wheels vs ground truth
EST=v83 BIAS=0.01 ./replay_bag.sh 1           # S3: biased gyro
EST=v83 DROP=curve ./replay_bag.sh 1          # S4: 2 s gyro gap
EST=v83 RL=1 ./replay_bag.sh 1                # + robot_localization in the same playback
EST=v83 UKF=1 ./replay_bag.sh 1               # + my UKF in the same playback
python3 nees_check.py --est v83 1 2 3 4
python3 rl_compare.py --est v83
python3 ukf_compare.py --est v83
```

## Run it (Project 1)

```bash
# build
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash

# drive the path once with my controller
ros2 launch trex_description sim.launch.py controller:=wheel_vel_cont
ros2 run trex_control trex_diff_drive --ros-args -p use_sim_time:=true
ros2 run trex_control path_follower --ros-args -p use_sim_time:=true

# one graded run, or the full benchmark, then plots
cd ~/ros2_ws/src/trex_eval/scripts
./run_one.sh trex 0.4 1
./run_benchmark.sh
cd .. && python3 scripts/plot_results.py
```

## Future work

- Slow down over the last ~0.3 m, so neither controller stops short of the goal.
- Lookahead sweep (0.2 / 0.3 / 0.5 / 0.8 m) and speed-adaptive lookahead.
- Port `trex_diff_drive` to a C++ ros2_control controller plugin.
- Fix the filter's heading overconfidence (NEES) before fusing an absolute sensor.
- Project 3: an MPC controller plugin for Nav2.

## License

Apache-2.0
