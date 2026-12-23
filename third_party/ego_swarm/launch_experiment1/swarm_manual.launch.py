import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition, UnlessCondition
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory

# Swarm แบบ "manual goal": ทุกโดรน flight_type=1 รอ goal ที่ /drone_<id>/goal
# ใช้สำหรับให้ชั้นภายนอก (LLM) สั่งเป้าหมายรายตัว
# ปรับจำนวนโดรน: ros2 launch ego_planner swarm_manual.launch.py num_drones:=3

DRONE_CONFIGS = [
    {'drone_id': 0, 'init_x': -20.0, 'init_y': -9.0, 'init_z': 0.1},
    {'drone_id': 1, 'init_x': -20.0, 'init_y': -7.0, 'init_z': 0.1},
    {'drone_id': 2, 'init_x': -20.0, 'init_y': -5.0, 'init_z': 0.1},
    {'drone_id': 3, 'init_x': -20.0, 'init_y': -3.0, 'init_z': 0.1},
    {'drone_id': 4, 'init_x': -20.0, 'init_y': -1.0, 'init_z': 0.1},
    {'drone_id': 5, 'init_x': -20.0, 'init_y': 1.0,  'init_z': 0.1},
    {'drone_id': 6, 'init_x': -20.0, 'init_y': 3.0,  'init_z': 0.1},
    {'drone_id': 7, 'init_x': -20.0, 'init_y': 5.0,  'init_z': 0.1},
    {'drone_id': 8, 'init_x': -20.0, 'init_y': 7.0,  'init_z': 0.1},
    {'drone_id': 9, 'init_x': -20.0, 'init_y': 9.0,  'init_z': 0.1},
]


def spawn_drones(context):
    num = int(LaunchConfiguration('num_drones').perform(context))
    map_size_x = LaunchConfiguration('map_size_x')
    map_size_y = LaunchConfiguration('map_size_y')
    map_size_z = LaunchConfiguration('map_size_z')
    odom_topic = LaunchConfiguration('odom_topic')
    run_manual = os.path.join(get_package_share_directory('ego_planner'),
                              'launch', 'run_in_sim_manual.launch.py')
    actions = []
    for cfg in DRONE_CONFIGS[:num]:
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(run_manual),
            launch_arguments={
                'drone_id': str(cfg['drone_id']),
                'init_x': str(cfg['init_x']),
                'init_y': str(cfg['init_y']),
                'init_z': str(cfg['init_z']),
                'map_size_x': map_size_x,
                'map_size_y': map_size_y,
                'map_size_z': map_size_z,
                'odom_topic': odom_topic,
            }.items()
        ))
    return actions


def generate_launch_description():
    map_size_x = LaunchConfiguration('map_size_x', default=42.0)
    map_size_y = LaunchConfiguration('map_size_y', default=30.0)
    map_size_z = LaunchConfiguration('map_size_z', default=5.0)
    odom_topic = LaunchConfiguration('odom_topic', default='visual_slam/odom')
    use_mockamap = LaunchConfiguration('use_mockamap', default=False)
    num_drones = LaunchConfiguration('num_drones', default=10)
    # Stage 3: obstacle-map RNG seed (per-run map = run seed). Default 1.0 keeps
    # the original fixed map for legacy launches.
    map_seed = LaunchConfiguration('map_seed', default=1.0)

    map_size_x_cmd = DeclareLaunchArgument('map_size_x', default_value=map_size_x)
    map_size_y_cmd = DeclareLaunchArgument('map_size_y', default_value=map_size_y)
    map_size_z_cmd = DeclareLaunchArgument('map_size_z', default_value=map_size_z)
    odom_topic_cmd = DeclareLaunchArgument('odom_topic', default_value=odom_topic)
    use_mockamap_cmd = DeclareLaunchArgument('use_mockamap', default_value=use_mockamap)
    num_drones_cmd = DeclareLaunchArgument('num_drones', default_value=num_drones,
                                           description='How many drones to spawn (1-10)')

    map_generator_node = Node(
        package='map_generator', executable='random_forest', name='random_forest', output='screen',
        parameters=[
            {'map/x_size': 36.0}, {'map/y_size': 20.0}, {'map/z_size': 3.0}, {'map/resolution': 0.1},
            {'ObstacleShape/seed': ParameterValue(map_seed, value_type=float)},
            {'map/obs_num': 200},
            {'ObstacleShape/lower_rad': 0.5}, {'ObstacleShape/upper_rad': 0.7},
            {'ObstacleShape/lower_hei': 0.0}, {'ObstacleShape/upper_hei': 3.0},
            {'map/circle_num': 200},
            {'ObstacleShape/radius_l': 0.7}, {'ObstacleShape/radius_h': 0.5},
            {'ObstacleShape/z_l': 0.7}, {'ObstacleShape/z_h': 0.8}, {'ObstacleShape/theta': 0.5},
            {'sensing/radius': 5.0}, {'sensing/rate': 1.0}, {'min_distance': 1.2}
        ],
        condition=UnlessCondition(use_mockamap)
    )

    mockamap_node = Node(
        package='mockamap', executable='mockamap_node', name='mockamap_node', output='screen',
        remappings=[('/mock_map', '/map_generator/global_cloud')],
        parameters=[
            {'seed': 127}, {'update_freq': 0.5}, {'resolution': 0.1},
            {'x_length': PythonExpression(['int(', map_size_x, ')'])},
            {'y_length': PythonExpression(['int(', map_size_y, ')'])},
            {'z_length': PythonExpression(['int(', map_size_z, ')'])},
            {'type': 1}, {'complexity': 0.05}, {'fill': 0.12}, {'fractal': 1}, {'attenuation': 0.1}
        ],
        condition=IfCondition(use_mockamap)
    )

    ld = LaunchDescription()
    ld.add_action(map_size_x_cmd)
    ld.add_action(map_size_y_cmd)
    ld.add_action(map_size_z_cmd)
    ld.add_action(odom_topic_cmd)
    ld.add_action(use_mockamap_cmd)
    ld.add_action(num_drones_cmd)
    ld.add_action(map_generator_node)
    ld.add_action(mockamap_node)
    ld.add_action(OpaqueFunction(function=spawn_drones))
    return ld
