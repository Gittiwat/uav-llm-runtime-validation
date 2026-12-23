"""Launch the mission orchestrator.

Usage:
    ros2 launch llm_orchestrator orchestrator.launch.py
    ros2 launch llm_orchestrator orchestrator.launch.py mission_file:=/abs/path/mission.yaml
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('llm_orchestrator')
    default_mission = os.path.join(pkg_share, 'config', 'mission.yaml')

    mission_file = LaunchConfiguration('mission_file')
    log_csv = LaunchConfiguration('log_csv')
    allocator = LaunchConfiguration('allocator')
    llm_model = LaunchConfiguration('llm_model')
    llm_base_url = LaunchConfiguration('llm_base_url')
    llm_timeout = LaunchConfiguration('llm_timeout')
    llm_async = LaunchConfiguration('llm_async')
    safety = LaunchConfiguration('safety')
    # Convert on|off -> bool string ('True'/'False') for the node's bool param.
    safety_enabled = PythonExpression(["'", safety, "' == 'on'"])

    return LaunchDescription([
        DeclareLaunchArgument(
            'mission_file', default_value=default_mission,
            description='Path to the mission YAML file.'),
        DeclareLaunchArgument(
            'log_csv', default_value='orchestrator_log.csv',
            description='Path to the CSV event log (relative to cwd unless absolute).'),
        DeclareLaunchArgument(
            'allocator', default_value='hungarian',
            description='Allocator to use: hungarian | llm.'),
        DeclareLaunchArgument(
            'llm_model', default_value='deepseek/deepseek-chat',
            description='OpenRouter model id (allocator:=llm).'),
        DeclareLaunchArgument(
            'llm_base_url', default_value='https://openrouter.ai/api/v1',
            description='OpenAI-compatible base URL (allocator:=llm).'),
        DeclareLaunchArgument(
            'llm_timeout', default_value='10.0',
            description='LLM call timeout in seconds (allocator:=llm).'),
        DeclareLaunchArgument(
            'llm_async', default_value='true',
            description='Run LLM calls off the timer thread (allocator:=llm).'),
        DeclareLaunchArgument(
            'safety', default_value='on',
            description='Safety layer: on | off (off = Baseline B2, LLM-only, '
                        'raw LLM output, no filter/fallback).'),
        Node(
            package='llm_orchestrator',
            executable='orchestrator_node',
            name='llm_orchestrator',
            output='screen',
            parameters=[{
                'mission_file': mission_file,
                'log_csv': log_csv,
                'allocator': allocator,
                'llm_model': llm_model,
                'llm_base_url': llm_base_url,
                'llm_timeout': llm_timeout,
                'llm_async': llm_async,
                'safety_enabled': safety_enabled,
            }],
        ),
    ])
