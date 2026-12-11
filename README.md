# trex: a differential-drive robot with its own controller and path follower

**ROS 2 Jazzy · Gazebo Harmonic · ros2_control · Python**

![trex following the test path - animated](docs/trex_path_animated.gif)
*Animation of the recorded Gazebo ground truth (0.6 m/s, my controller).*

![trex in Gazebo(screen recording)](docs/trex_path.gif)
*Screen recording of the same path in Gazebo.*

I built a simulated two-wheeled robot, wrote my own diff-drive controller (kinematics and wheel odometry) and a pure-pursuit path follower, then benchmarked it against the stock `diff_drive_controller` from ros2_controllers, graded against Gazebo's ground truth.

**Result:** across 24 runs (2 controllers × 3 speeds × 4 runs), every run met all four targets. My controller **matched** the stock one: tracking RMS 0.87–1.31 cm, worst deviation ≤ 3.14 cm, odometry drift ≤ 0.13 %, final position error ≤ 2.31 cm.

**Project 2 (in progress):** my own C++ EKF on the same robot, fusing wheel odometry with a simulated IMU. On nominal drives it halves the heading error (RMS 0.070° vs 0.142° for wheel odometry); on a split-μ ice test it keeps the heading within 0.4° where wheel odometry ends 45° off.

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
| `trex_eval` | `run_recorder`: grades one run against ground truth. `drift_monitor`: live odometry vs truth. `scripts/`: one-command runs, the full benchmark, plots, rosbag record/replay and analysis for the EKF |
| `trex_estimation` | *Work in progress:* my EKF (C++, Eigen, gtest) fusing wheel odometry and a simulated IMU; publishes `/trex_est/odom` |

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

## Run it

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
- State estimation with an EKF: in progress in `trex_estimation` (Project 2).

## License

Apache-2.0
