# sim.launch.py: start Gazebo, spawn trex, bridge the clock, and start the controllers.
# Run: ros2 launch trex_description sim.launch.py

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.substitutions import Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    # Installed share folder of this package (install/trex_description/share/...).
    pkg_share = FindPackageShare('trex_description')

    # Path to the robot model.
    xacro_file = PathJoinSubstitution([pkg_share, 'urdf', 'robot.urdf.xacro'])

    # Run xacro at launch time; the resulting URDF text becomes a parameter.
    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    # robot_state_publisher: URDF + /joint_states -> TF for every link.
    # Publishes /robot_description, which the spawner below reads.
    # use_sim_time: follow Gazebo's /clock so TF timestamps match sim data.
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description,
                     'use_sim_time': True}],
        output='screen',
    )

    # Gazebo Harmonic. '-r' = start running (not paused); empty.sdf = flat ground + sun.
    gazebo = IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py']),
        launch_arguments={'gz_args': '-r empty.sdf'}.items(),
    )

    # Put the robot into Gazebo from the /robot_description topic, dropped from 5 cm.
    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description', '-name', 'trex', '-z', '0.05'],
        output='screen',
    )

    # Bridge Gazebo's clock into ROS ('[' = Gazebo -> ROS only).
    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                   '/ground_truth/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                   '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU'],
        output='screen',
    )

    controller_arg = DeclareLaunchArgument(
        'controller',
        default_value='diff_cont',
        description='Controller to spawn (diff_cont or wheel_vel_cont)',
    )

    # Controllers run inside Gazebo's controller manager (started by the plugin in the xacro).
    # A spawner asks that manager to load and activate one controller from controllers.yaml.

    # joint_state_broadcaster: wheel positions/velocities -> /joint_states (so TF moves the wheels).
    jsb_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster'],
        output='screen',
    )

    # Drive controller, picked with the 'controller' launch argument (default: diff_cont).
    #   diff_cont      -> /diff_cont/cmd_vel (TwistStamped) -> wheel speeds; publishes /diff_cont/odom and odom TF.
    #   wheel_vel_cont -> /wheel_vel_cont/commands ([left, right] rad/s) straight to the joints;
    #                     trex_diff_drive (trex_control) does the kinematics and odometry.
    # Only one can run at a time: both claim the wheel velocity interfaces.
    drive_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[LaunchConfiguration('controller')],
        output='screen',
    )

    return LaunchDescription([rsp, gazebo, spawn, clock_bridge, controller_arg, jsb_spawner, drive_spawner])
