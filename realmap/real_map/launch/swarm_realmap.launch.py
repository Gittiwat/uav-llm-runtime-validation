# Swarm on an OpenStreetMap-derived scene (real_map).
# Replaces the random_forest map of swarm_manual.launch.py with real_map/realmap_publisher and
# takes map size, grid resolution, ceiling and drone start positions from <scene_dir>/scene.yaml.
# Every drone uses flight_type 1. With use_relay:=true (default) the orchestrator still publishes on
# /drone_<id>/goal, real_map/waypoint_relay turns each goal into A* waypoints around the scene obstacles
# and the planner listens on /drone_<id>/goal_wp. With use_relay:=false the planner listens on
# /drone_<id>/goal directly, as in swarm_manual.
#
#   ros2 launch real_map swarm_realmap.launch.py scene_dir:=$HOME/drone_ws/scenes/farm_nonmuang num_drones:=3
import os
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def setup(context):
    scene_dir = os.path.expanduser(LaunchConfiguration('scene_dir').perform(context))
    num = int(LaunchConfiguration('num_drones').perform(context))
    max_vel = LaunchConfiguration('max_vel').perform(context)
    odom_topic = LaunchConfiguration('odom_topic').perform(context)
    scene = yaml.safe_load(open(os.path.join(scene_dir, 'scene.yaml')))
    if num > len(scene['starts']):
        raise RuntimeError(f"scene has {len(scene['starts'])} start positions, num_drones={num}")
    actions = [Node(package='real_map', executable='realmap_publisher', name='realmap_publisher', output='screen',
                    parameters=[{'pcd_path': os.path.join(scene_dir, 'map.pcd')},
                                {'topic': '/map_generator/global_cloud'}, {'frame_id': 'world'}, {'rate': 1.0}])]
    if LaunchConfiguration('show_mesh').perform(context).lower() in ('true', '1') and \
            os.path.isdir(os.path.join(scene_dir, 'meshes')):
        # solid meshes, targets and starts for RViz (needs meshes/ from mesh_export.py)
        actions.append(Node(package='real_map', executable='scene_markers', name='scene_markers', output='screen',
                            parameters=[{'scene_dir': scene_dir}, {'include_ground': False}]))
    use_relay = LaunchConfiguration('use_relay').perform(context).lower() in ('true', '1')
    if use_relay:
        actions.append(Node(package='real_map', executable='waypoint_relay', name='waypoint_relay', output='screen',
                            parameters=[{'scene_dir': scene_dir}, {'num_drones': num},
                                        {'odom_topic': odom_topic},
                                        {'log_csv': LaunchConfiguration('relay_log').perform(context)}],
                            # planners only listen on goal_wp: if the relay dies, stop the whole launch
                            on_exit=Shutdown(reason='waypoint_relay exited')))
    run =os.path.join(get_package_share_directory('real_map'), 'launch', 'run_in_sim_realmap.launch.py')
    for i, s in enumerate(scene['starts'][:num]):
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(run), launch_arguments={
            'drone_id': str(i),
            'init_x': str(s['x']), 'init_y': str(s['y']), 'init_z': str(s['z']),
            'map_size_x': str(scene['map_size_x']), 'map_size_y': str(scene['map_size_y']),
            'map_size_z': str(scene['map_size_z']),
            'grid_resolution': str(scene['grid_resolution']),
            'virtual_ceil_height': str(scene['virtual_ceil_height']),
            'max_vel': max_vel,
            'odom_topic': odom_topic,
            'goal_suffix': 'goal_wp' if use_relay else 'goal',
        }.items()))
    return actions


def generate_launch_description():
    ld = LaunchDescription()
    ld.add_action(DeclareLaunchArgument('scene_dir', description='Folder with scene.yaml and map.pcd from osm2scene.py'))
    ld.add_action(DeclareLaunchArgument('num_drones', default_value='3'))
    ld.add_action(DeclareLaunchArgument('max_vel', default_value='2.0'))
    ld.add_action(DeclareLaunchArgument('odom_topic', default_value='visual_slam/odom'))
    ld.add_action(DeclareLaunchArgument('show_mesh', default_value='true',
                                        description='Publish scene meshes, targets and starts on /realmap/scene_markers'))
    ld.add_action(DeclareLaunchArgument('use_relay', default_value='true',
                                        description='Route goals through real_map/waypoint_relay (A* waypoints)'))
    ld.add_action(DeclareLaunchArgument('relay_log', default_value='',
                                        description='CSV file for one row per relay plan (empty = no CSV)'))
    ld.add_action(OpaqueFunction(function=setup))
    return ld
