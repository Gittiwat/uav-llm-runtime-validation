from glob import glob
from setuptools import setup

setup(
    name='real_map',
    version='0.1.0',
    packages=['real_map'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/real_map']),
        ('share/real_map', ['package.xml']),
        ('share/real_map/launch', glob('launch/*.launch.py')),
        ('share/real_map/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={'console_scripts': [
        'realmap_publisher = real_map.realmap_publisher:main',
        'send_test_goals = real_map.send_test_goals:main',
        'scene_markers = real_map.scene_markers:main',
        'waypoint_relay = real_map.waypoint_relay:main',
        'odom_rate_logger = real_map.odom_rate_logger:main',
    ]},
)
