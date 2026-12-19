# nav.launch.py: start the Nav2 nodes trex needs (Project 3, step 3.0).
# CHECKED 2026-12-18: TODOs 8-12 all correct. No code changed; comments expanded for later reference.
#
# RUN (after the sim and your controller are up, 3 terminals as in Project 1):
#   T1  ros2 launch trex_description sim.launch.py controller:=wheel_vel_cont
#   T2  ros2 run trex_control trex_diff_drive --ros-args -p use_sim_time:=true
#   T3  ros2 launch trex_nav nav.launch.py            (add rviz:=false to skip RViz)
#
# WHAT STARTS
#   map_to_odom          static TF map -> odom (identity; stands in for AMCL)
#   map_server           blank map on /map
#   planner_server       goal -> path (global costmap inside)
#   controller_server    path -> /trex_cont/cmd_vel at 20 Hz (local costmap inside). RPP now, MPC in 3.4
#   behavior_server      recovery moves (spin, back up, drive on heading, wait)
#   bt_navigator         behaviour tree; serves the /navigate_to_pose action
#   lifecycle_manager    configures then activates the 5 Nav2 nodes above, in list order
#   rviz2                Nav2's default view, optional
#
# A LAUNCH FILE ONLY DESCRIBES: generate_launch_description() returns a list of things to start.
# Nothing runs while Python executes this file; `ros2 launch` starts them afterwards.

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # ------------------------------------------------------------------ file paths
    # FindPackageShare -> install/trex_nav/share/trex_nav (the INSTALLED copy, not src/).
    # That's why CMakeLists.txt installs config/ maps/ launch/, and why edits need a rebuild.
    # These are "substitutions": filled in when ros2 launch runs, not when Python reads the file.
    pkg = FindPackageShare('trex_nav')
    params = PathJoinSubstitution([pkg, 'config', 'nav2_params.yaml'])
    map_yaml = PathJoinSubstitution([pkg, 'maps', 'blank_map.yaml'])
    # Borrow Nav2's ready-made RViz layout (map, costmaps, path, Nav2 Goal button).
    # This is the only reason package.xml depends on nav2_bringup.
    rviz_cfg = PathJoinSubstitution([FindPackageShare('nav2_bringup'), 'rviz', 'nav2_default_view.rviz'])

    # `ros2 launch trex_nav nav.launch.py rviz:=false` -> no RViz (saves CPU/GPU on benchmark runs).
    rviz_arg = DeclareLaunchArgument('rviz', default_value='true', description='Start RViz')

    # ------------------------------------------------------------------ lifecycle order
    # TODO 8 (correct). The lifecycle manager configures them in THIS order, then activates in
    # this order: dependencies first.
    #   map_server first     -> /map exists before the global costmap (in planner_server) wants it
    #   planner, controller  -> the two servers the behaviour tree calls
    #   behavior_server      -> recoveries
    #   bt_navigator last    -> it connects to all the action servers above when it activates
    # A node NOT in this list stays "unconfigured" forever (Q6b: leave out bt_navigator ->
    # /navigate_to_pose is never served and goals are rejected).
    lifecycle_nodes = [
        'map_server',
        'planner_server',
        'controller_server',
        'behavior_server',
        'bt_navigator',
    ]

    # ------------------------------------------------------------------ cmd_vel remap
    # TODO 9 (correct). Nav2 publishes on the relative name 'cmd_vel'.
    # trex_diff_drive listens on /trex_cont/cmd_vel. A remap (from, to) renames the topic for
    # that one node only, so no code changes on either side.
    # To drive the stock diff_cont instead: ('cmd_vel', '/diff_cont/cmd_vel').
    cmd_remap = [('cmd_vel', '/trex_cont/cmd_vel')]

    # ------------------------------------------------------------------ map -> odom
    # TODO 10 (correct). map is the PARENT, odom the child: the tree is map -> odom -> base_footprint.
    # No --x/--y/--yaw given -> identity: "map IS odom". On a real robot AMCL publishes this and
    # keeps correcting odometry drift with the lidar; here drift is never corrected (Q3c).
    # Static = published once on /tf_static (latched), not repeated like /tf.
    map_to_odom = Node(
        package='tf2_ros', executable='static_transform_publisher', name='map_to_odom',
        arguments=['--frame-id', 'map', '--child-frame-id', 'odom'],
        parameters=[{'use_sim_time': True}],
    )

    # ------------------------------------------------------------------ Nav2 nodes
    # Every Nav2 node gets the same params file; each reads only the block with its own name.
    # name= must match those block names AND the lifecycle list above.

    map_server = Node(
        package='nav2_map_server', executable='map_server', name='map_server', output='screen',
        # A list of parameter sources: later entries override earlier ones.
        # The YAML leaves yaml_filename empty; the dict fills in the installed path.
        parameters=[params, {'yaml_filename': map_yaml}],
    )

    planner = Node(
        package='nav2_planner', executable='planner_server', name='planner_server',
        output='screen', parameters=[params],
    )

    # TODO 11 (correct). The node your MPC will live in (step 3.4: only the YAML's FollowPath
    # plugin string changes, this launch block stays the same).
    # It publishes cmd_vel, so it gets the remap.
    controller = Node(
        package='nav2_controller', executable='controller_server', name='controller_server',
        output='screen', parameters=[params], remappings=cmd_remap,
    )

    # Recoveries (spin, back up...) also drive the robot -> same remap.
    behaviors = Node(
        package='nav2_behaviors', executable='behavior_server', name='behavior_server',
        output='screen', parameters=[params], remappings=cmd_remap,
    )

    # No remap: bt_navigator never publishes cmd_vel, it only calls the other servers' actions.
    bt_navigator = Node(
        package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator',
        output='screen', parameters=[params],
    )

    # ------------------------------------------------------------------ lifecycle manager
    # TODO 12 (correct).
    #   use_sim_time  same clock as everything else
    #   autostart     True: configure + activate right after launch (False: wait for a
    #                 'startup' service call or the RViz Nav2 panel button)
    #   node_names    which nodes to manage, in order (TODO 8)
    # It also watches them ("bond"): if one dies, it brings the others down safely.
    lifecycle_manager = Node(
        package='nav2_lifecycle_manager', executable='lifecycle_manager',
        name='lifecycle_manager_navigation', output='screen',
        parameters=[{
            'use_sim_time': True,
            'autostart': True,
            'node_names': lifecycle_nodes,
        }],
    )

    # ------------------------------------------------------------------ RViz
    # Started only if rviz:=true (the default). IfCondition reads the launch argument.
    rviz = Node(
        package='rviz2', executable='rviz2', arguments=['-d', rviz_cfg],
        parameters=[{'use_sim_time': True}], condition=IfCondition(LaunchConfiguration('rviz')),
    )

    # Order in this list = order ros2 launch starts the processes. They start almost at once;
    # the real ordering is done by the lifecycle manager above.
    return LaunchDescription([rviz_arg, map_to_odom, map_server, planner, controller,
                              behaviors, bt_navigator, lifecycle_manager, rviz])
