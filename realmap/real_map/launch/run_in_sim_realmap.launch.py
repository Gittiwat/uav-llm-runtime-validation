# real_map copy of ego_planner run_in_sim_manual.launch.py (stage5_code/ego_launch_used).
# Changes: includes real_map advanced_param_realmap.launch.py and passes grid_resolution,
# virtual_ceil_height and max_vel. simulator.launch.py of ego_planner is used unchanged.
# goal_suffix (default 'goal') sets the planner goal topic /drone_<id>/<goal_suffix>; swarm_realmap
# passes 'goal_wp' when the waypoint relay is on.
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory

# Per-drone launch สำหรับ "manual goal" mode (flight_type=1).
# โดรนแต่ละตัวจะรอ goal ที่ topic /drone_<id>/goal (geometry_msgs/PoseStamped)
# แทนที่จะบิน preset waypoint อัตโนมัติ -> เหมาะกับชั้น LLM ที่สั่งทีละตัว

def generate_launch_description():
    map_size_x = LaunchConfiguration('map_size_x', default=42.0)
    map_size_y = LaunchConfiguration('map_size_y', default=30.0)
    map_size_z = LaunchConfiguration('map_size_z', default=5.0)
    init_x = LaunchConfiguration('init_x', default=0.0)
    init_y = LaunchConfiguration('init_y', default=0.0)
    init_z = LaunchConfiguration('init_z', default=0.0)
    drone_id = LaunchConfiguration('drone_id', default=0)
    odom_topic = LaunchConfiguration('odom_topic', default='visual_slam/odom')
    obj_num = LaunchConfiguration('obj_num', default=10)

    map_size_x_cmd = DeclareLaunchArgument('map_size_x', default_value=map_size_x)
    map_size_y_cmd = DeclareLaunchArgument('map_size_y', default_value=map_size_y)
    map_size_z_cmd = DeclareLaunchArgument('map_size_z', default_value=map_size_z)
    init_x_cmd = DeclareLaunchArgument('init_x', default_value=init_x)
    init_y_cmd = DeclareLaunchArgument('init_y', default_value=init_y)
    init_z_cmd = DeclareLaunchArgument('init_z', default_value=init_z)
    drone_id_cmd = DeclareLaunchArgument('drone_id', default_value=drone_id)
    odom_topic_cmd = DeclareLaunchArgument('odom_topic', default_value=odom_topic)
    obj_num_cmd = DeclareLaunchArgument('obj_num', default_value=obj_num)

    grid_resolution = LaunchConfiguration('grid_resolution', default=0.1)
    virtual_ceil_height = LaunchConfiguration('virtual_ceil_height', default=2.9)
    max_vel = LaunchConfiguration('max_vel', default=2.0)
    grid_resolution_cmd = DeclareLaunchArgument('grid_resolution', default_value=grid_resolution)
    virtual_ceil_height_cmd = DeclareLaunchArgument('virtual_ceil_height', default_value=virtual_ceil_height)
    max_vel_cmd = DeclareLaunchArgument('max_vel', default_value=max_vel)
    goal_suffix = LaunchConfiguration('goal_suffix', default='goal')
    goal_suffix_cmd = DeclareLaunchArgument('goal_suffix', default_value=goal_suffix)

    use_dynamic = LaunchConfiguration('use_dynamic', default=True)
    use_dynamic_cmd = DeclareLaunchArgument('use_dynamic', default_value=use_dynamic)

    # Include advanced parameters -> flight_type=1 + per-drone goal topic
    advanced_param_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('real_map'), 'launch', 'advanced_param_realmap.launch.py')),
        launch_arguments={
            'drone_id': drone_id,
            'map_size_x_': map_size_x,
            'map_size_y_': map_size_y,
            'map_size_z_': map_size_z,
            'odometry_topic': odom_topic,
            'obj_num_set': obj_num,
            'camera_pose_topic': 'pcl_render_node/camera_pose',
            'depth_topic': 'pcl_render_node/depth',
            'cloud_topic': 'pcl_render_node/cloud',
            'cx': str(321.04638671875),
            'cy': str(243.44969177246094),
            'fx': str(387.229248046875),
            'fy': str(387.229248046875),
            'max_vel': max_vel,
            'grid_resolution': grid_resolution,
            'virtual_ceil_height': virtual_ceil_height,
            'max_acc': str(3.0),
            'planning_horizon': str(7.5),
            'use_distinctive_trajs': 'True',
            # --- key changes ---
            'flight_type': str(1),                              # MANUAL_TARGET: รอ goal จาก topic
            'goal_topic': ['/drone_', drone_id, '/', goal_suffix],  # per-drone goal channel
        }.items()
    )

    traj_server_node = Node(
        package='ego_planner',
        executable='traj_server',
        name=['drone_', drone_id, '_traj_server'],
        output='screen',
        remappings=[
            ('position_cmd', ['drone_', drone_id, '_planning/pos_cmd']),
            ('planning/bspline', ['drone_', drone_id, '_planning/bspline'])
        ],
        parameters=[{'traj_server/time_forward': 1.0}]
    )

    simulator_include = IncludeLaunchDescription(PythonLaunchDescriptionSource(
        os.path.join(get_package_share_directory('ego_planner'), 'launch', 'simulator.launch.py')),
        launch_arguments={
            'use_dynamic_cmd': use_dynamic,
            'drone_id': drone_id,
            'map_size_x_': map_size_x,
            'map_size_y_': map_size_y,
            'map_size_z_': map_size_z,
            'init_x_': init_x,
            'init_y_': init_y,
            'init_z_': init_z,
            'odometry_topic': odom_topic
        }.items()
    )

    ld = LaunchDescription()
    ld.add_action(map_size_x_cmd)
    ld.add_action(map_size_y_cmd)
    ld.add_action(map_size_z_cmd)
    ld.add_action(init_x_cmd)
    ld.add_action(init_y_cmd)
    ld.add_action(init_z_cmd)
    ld.add_action(drone_id_cmd)
    ld.add_action(odom_topic_cmd)
    ld.add_action(obj_num_cmd)
    ld.add_action(use_dynamic_cmd)
    ld.add_action(grid_resolution_cmd)
    ld.add_action(virtual_ceil_height_cmd)
    ld.add_action(max_vel_cmd)
    ld.add_action(goal_suffix_cmd)
    ld.add_action(advanced_param_include)
    ld.add_action(traj_server_node)
    ld.add_action(simulator_include)
    return ld
