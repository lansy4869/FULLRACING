from setuptools import find_packages, setup


package_name = "vda_rhp_planner"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name + "/config",
            [
                "config/stage1.yaml",
                "config/stage2.yaml",
                "config/rhp_fixed.yaml",
                "config/rhp_adaptive.yaml",
                "config/vehicle.yaml",
            ],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="jetson",
    maintainer_email="jetson@todo.todo",
    description="ROS adapter shell for VDA-RHP planning.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "vda_rhp_stage1 = vda_rhp_planner.stage1_node:main",
            "vda_rhp_stage2 = vda_rhp_planner.stage2_node:main",
            "vda_rhp_controller = vda_rhp_planner.rhp_node:main",
        ],
    },
)
