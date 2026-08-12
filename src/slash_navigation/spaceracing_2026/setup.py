from setuptools import setup

package_name = 'spaceracing_2026'

setup(
    name=package_name,
    version='0.0.1',
    # Keep the install surface explicit.  Experiments and archived controllers
    # live outside this ROS package and must never become importable by accident.
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/third_party', [
            'third_party/BDEvan5_f1tenth_benchmarks_LICENSE.md',
        ]),
    ],
    install_requires=['setuptools', 'numpy', 'scipy', 'numba'],
    zip_safe=True,
    maintainer='jetson',
    maintainer_email='jetson@todo.todo',
    description='SpaceRacing 2026 mapless racing controllers',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'bdevan5_ftg_functional = spaceracing_2026.bdevan5_ftg_node:main',
            'disparity_extender_functional = spaceracing_2026.disparity_extender_node:main',
            'global_centerline_pure_pursuit = spaceracing_2026.global_pure_pursuit_node:main',
            'mapless_rh_highspeed = spaceracing_2026.mapless_rh_highspeed_node:main',
            'mapless_rh_highspeed_fresh = spaceracing_2026.mapless_rh_highspeed_fresh_node:main',
            'mapless_rh_continuous = spaceracing_2026.mapless_rh_continuous_node:main',
            'mapless_rh_local_time_gain = spaceracing_2026.mapless_rh_local_time_gain_node:main',
            'mapless_rh_sn_lptg = spaceracing_2026.mapless_rh_sn_lptg_node:main',
            'mapless_rh_sn_lptg_async_shadow = spaceracing_2026.mapless_rh_sn_lptg_async_shadow_node:main',
            'mapless_rh_sn_lptg_async_active = spaceracing_2026.mapless_rh_sn_lptg_async_active_node:main',
            'mapless_rh_local_time_gain_hardware = spaceracing_2026.mapless_rh_local_time_gain_hardware_node:main',
            'mapless_rh_local_time_gain_hardware_motion_hold = spaceracing_2026.mapless_rh_local_time_gain_hardware_motion_hold_node:main',
            'mapless_rh_local_time_gain_hardware_side_commit = spaceracing_2026.mapless_rh_local_time_gain_hardware_side_commit_node:main',
            'global_raceline_advisor_node = spaceracing_2026.global_raceline_advisor_node:main',
        ],
    },
)
