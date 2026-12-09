// imu_echo_node.cpp
// ---------------------------------------------------------------------------
// First rclcpp (C++ ROS 2) node. Subscribes to /imu and, once per wall-clock second,
// prints: how many messages arrived, the time step dt between the last two, and the
// latest gyro z. The EKF node in step 5 has the same skeleton: class + subscriptions
// + callbacks + members, so this is its warm-up.
//
// Lives in: trex_estimation/src/imu_echo_node.cpp
// Built by: add_executable(imu_echo ...) in CMakeLists.txt
// Run:      ros2 run trex_estimation imu_echo --ros-args -p use_sim_time:=true
// ---------------------------------------------------------------------------

#include <chrono>    // time durations (1s)
#include <memory>    // std::make_shared, shared pointers

#include "rclcpp/rclcpp.hpp"         // ROS 2 C++ client library (Python: import rclpy)
#include "sensor_msgs/msg/imu.hpp"   // generated C++ type for sensor_msgs/msg/Imu

using namespace std::chrono_literals;   // enables the literal 1s (= one second)

// A node is a class that inherits from rclcpp::Node.   Python: class ImuEcho(Node)
class ImuEcho : public rclcpp::Node
{
public:
  // Constructor: runs once when the node is created.
  // ": Node("imu_echo")" calls the parent constructor with the node's name
  // BEFORE the body runs.   Python: super().__init__('imu_echo')
  ImuEcho()
  : Node("imu_echo")
  {
    // Subscription. <sensor_msgs::msg::Imu> = the message type (a template argument).
    //   "/imu"                  topic (same name a real IMU driver would publish)
    //   SensorDataQoS()         best effort, small queue: newest data wins, late data is dropped
    //   [this](...) {...}       a lambda (inline function). [this] lets it call our methods.
    //                           ConstSharedPtr = a shared, read-only pointer to the message:
    //                           no copy of the data, and we can't modify it by accident.
    sub_ = create_subscription<sensor_msgs::msg::Imu>(
      "/imu",
      rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {on_imu(msg);});

    // Wall timer: every 1 s of REAL time, call report().
    // On purpose not sim time: if Gazebo runs slower than real time (RTF < 1),
    // fewer than 100 messages arrive per real second, and this makes that visible.
    timer_ = create_wall_timer(1s, [this]() {report();});
  }

private:
  // Called once per /imu message (100 per sim second).
  void on_imu(sensor_msgs::msg::Imu::ConstSharedPtr msg)
  {
    // msg->field: "->" reaches through a pointer. (Python: msg.field)
    // rclcpp::Time wraps the stamp (sec + nanosec); .seconds() returns one double.
    // We use the SENSOR's stamp (when Gazebo took the sample), not the arrival time.
    const double t = rclcpp::Time(msg->header.stamp).seconds();

    // dt from real stamps: if a message is lost (like the 97.85 Hz run), dt becomes 0.02
    // instead of 0.01, and an EKF using this dt still integrates the right amount of time.
    // Guard: there is no "previous" message the first time (last_t_ still 0).
    if (last_t_ > 0.0) {
      dt_ = t - last_t_;
    }
    last_t_ = t;                         // remember for the next message

    gyro_z_ = msg->angular_velocity.z;   // yaw rate, rad/s: the one IMU value the EKF will use
    count_++;                            // messages since the last report
  }

  // Called by the timer once per wall second.
  void report()
  {
    // RCLCPP_INFO = ROS logger with printf-style formatting:
    //   %d integer,  %.4f float with 4 decimals,  %+.5f always shows + or -
    // The arguments after the format string must match the % slots in order and type.
    RCLCPP_INFO(
      get_logger(), "msgs in last wall second: %d   last dt: %.4f s   gyro z: %+.5f rad/s",
      count_, dt_, gyro_z_);
    count_ = 0;                          // start counting the next second
  }

  // Member variables. C++ needs a type for each; the trailing _ is ROS style for members.
  // The subscription and timer must be stored: if they were local variables in the
  // constructor, they would be destroyed when it returns and the callbacks would stop.
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  double last_t_{0.0};   // {0.0} = initial value (C++ doesn't zero variables for you)
  double dt_{0.0};
  double gyro_z_{0.0};
  int count_{0};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);                    // start ROS; reads --ros-args (e.g. use_sim_time)
  rclcpp::spin(std::make_shared<ImuEcho>());   // create the node (shared pointer) and process
                                               // callbacks until Ctrl+C
  rclcpp::shutdown();                          // clean up
  return 0;                                    // 0 = success
}
