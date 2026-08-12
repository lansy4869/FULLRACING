from setuptools import find_packages, setup

package_name = "f1tenth_gym_ros_bridge"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=[
        "setuptools",
        "gym==0.19.0",
        "numpy>=1.18.0,<=1.22.0",
        "PyYAML>=5.3.1",
        "Pillow>=9.0.1",
        "f110-gym==0.2.1",
    ],
    zip_safe=True,
    maintainer="wjh",
    maintainer_email="wjh@localhost",
    description="ROS 2 bridge for f1tenth_gym and battle_fast2.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "f1tenth_gym_bridge = f1tenth_gym_ros_bridge.gym_bridge_node:main",
        ],
    },
)
