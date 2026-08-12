from pathlib import Path

from setuptools import find_packages, setup


package_name = "fullracing_bringup"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml", "PROVENANCE.md"]),
        (
            "share/" + package_name + "/launch",
            [str(path) for path in sorted(Path("launch").glob("*.launch.py"))],
        ),
    ],
    install_requires=["setuptools", "PyYAML"],
    zip_safe=True,
    maintainer="jetson",
    maintainer_email="jetson@todo.todo",
    description="Bounded hardware shadow/prearm bringup without VESC",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "hardware_scan_pool = "
            "fullracing_bringup.hardware_scan_pool_node:main",
            "hardware_guard = "
            "fullracing_bringup.hardware_guard_node:main",
        ],
    },
)
