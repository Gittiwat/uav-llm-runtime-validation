# RViz with the ego_planner default view plus the realmap scene meshes (/realmap/scene_markers).
# realmap.rviz is ego_planner default.rviz (stage5_code/ego_launch_used) with one MarkerArray display added.
#   ros2 launch real_map rviz_realmap.launch.py
import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('real_map'), 'rviz', 'realmap.rviz')
    return LaunchDescription([Node(package='rviz2', executable='rviz2', output='screen',
                                   arguments=['--display-config', cfg])])
