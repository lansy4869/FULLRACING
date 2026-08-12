from pathlib import Path

from setuptools import find_packages, setup


package_name = "vda_rhp_benchmark"


def config_data_files():
    """Install only the Battle/v9 runtime closure, not legacy experiments."""
    allowed = {
        Path("config/bag_topics.yaml"),
        Path("config/gates.yaml"),
        Path("config/rosbag_qos.yaml"),
        Path("config/cases/mco_battle_fast2_baseline_lap.yaml"),
        Path("config/cases/mco_mapless_rh_local_time_gain_lap.yaml"),
    }
    grouped = {}
    for path in sorted(allowed):
        if not path.is_file():
            raise FileNotFoundError("required runtime config is missing: {}".format(path))
        destination = "share/{}/{}".format(package_name, path.parent)
        grouped.setdefault(destination, []).append(str(path))
    return sorted(grouped.items())


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    package_data={
        "vda_rhp_benchmark.frozen": ["*.b64", "*.yaml"],
    },
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml"]),
    ] + config_data_files(),
    install_requires=["setuptools", "PyYAML", "numpy", "Pillow", "scipy"],
    zip_safe=True,
    maintainer="jetson",
    maintainer_email="jetson@todo.todo",
    description="Isolated VDA-RHP case manifests and benchmark orchestration.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "vda_rhp_run_case = vda_rhp_benchmark.case_runner:main",
            "vda_rhp_run_campaign = vda_rhp_benchmark.campaign_runner:main",
            "vda_rhp_battle_fast2_baseline = "
            "vda_rhp_benchmark.battle_fast2_baseline_node:main",
            "vda_rhp_compare_mapless_rh_ab = "
            "vda_rhp_benchmark.mapless_rh_ab_comparator:main",
            "vda_rhp_zero_command = vda_rhp_benchmark.zero_command_node:main",
        ],
    },
)
