"""FULLRACING first hardware stage: sensor/controller shadow plus prearm guard.

This launch deliberately has no VESC/converter/mux action and no argument that
can add one.  The guard remains unconditionally non-armable and publishes only
to an isolated topic with no consumer in this launch description.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from fullracing_bringup.hardware_contract import (
    CANDIDATE_TOPIC,
    CONTROLLER_REMAPS,
    CONTROL_SCAN_TOPIC,
    DEFAULT_MAX_SPEED_MPS,
    FORMAL_CASE_FILENAME,
    GUARD_PARAMETERS,
    ISOLATED_GUARD_OUTPUT_TOPIC,
    JOY_PARAMETERS,
    LIVOX_PARAMETERS,
    LIVOX_POINTCLOUD2_TOPIC,
    POINTCLOUD_TO_SCAN_PARAMETERS,
    RAW_SCAN_TOPIC,
    SCAN_POOL_PARAMETERS,
    controller_parameters_from_formal_case,
    qualified_speed_profile,
    validate_static_contract,
)


def _launch_setup(context):
    target = LaunchConfiguration("target").perform(context)
    stage = LaunchConfiguration("stage").perform(context)
    if target != "hardware" or stage != "shadow":
        raise RuntimeError(
            "this bounded launch accepts only target:=hardware stage:=shadow"
        )
    speed = qualified_speed_profile(
        LaunchConfiguration("max_speed_mps").perform(context)
    )
    validate_static_contract()

    formal_share = Path(get_package_share_directory("vda_rhp_benchmark"))
    formal_case = formal_share / "config" / "cases" / FORMAL_CASE_FILENAME
    controller_parameters = controller_parameters_from_formal_case(formal_case)

    livox_parameters = dict(LIVOX_PARAMETERS)
    livox_share = Path(get_package_share_directory("livox_ros_driver2"))
    livox_parameters["user_config_path"] = str(
        livox_share / "config" / "MID360_config.json"
    )

    guard_parameters = dict(GUARD_PARAMETERS)
    guard_parameters["max_speed_mps"] = speed
    # Deliberately overwrite any future constant drift at the launch boundary.
    guard_parameters["arming_enabled"] = False

    return [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="fullracing_livox_static_tf",
            arguments=["0.27", "0", "0.20", "0", "0", "0", "base_link", "livox_frame"],
            output="screen",
        ),
        Node(
            package="livox_ros_driver2",
            executable="livox_ros_driver2_node",
            name="livox_lidar_publisher",
            parameters=[livox_parameters],
            output="screen",
        ),
        Node(
            package="pointcloud_to_laserscan",
            executable="pointcloud_to_laserscan_node",
            name="fullracing_pointcloud_to_laserscan",
            remappings=[
                ("cloud_in", LIVOX_POINTCLOUD2_TOPIC),
                ("scan", RAW_SCAN_TOPIC),
            ],
            parameters=[POINTCLOUD_TO_SCAN_PARAMETERS],
            output="screen",
        ),
        Node(
            package="fullracing_bringup",
            executable="hardware_scan_pool",
            name="fullracing_hardware_scan_pool",
            parameters=[SCAN_POOL_PARAMETERS],
            output="screen",
        ),
        Node(
            package="spaceracing_2026",
            executable="mapless_rh_local_time_gain_hardware_side_commit",
            name="mapless_rh_v9_shadow",
            parameters=[controller_parameters],
            remappings=list(CONTROLLER_REMAPS),
            arguments=["--ros-args", "--log-level", "error"],
            output="screen",
        ),
        Node(
            package="joy",
            executable="joy_node",
            name="fullracing_joy",
            parameters=[JOY_PARAMETERS],
            output="screen",
        ),
        Node(
            package="fullracing_bringup",
            executable="hardware_guard",
            name="fullracing_hardware_guard",
            parameters=[guard_parameters],
            output="screen",
        ),
    ]


def generate_launch_description():
    # CANDIDATE_TOPIC/CONTROL_SCAN_TOPIC/ISOLATED_GUARD_OUTPUT_TOPIC are
    # intentionally referenced here as an auditable human-readable contract.
    assert CANDIDATE_TOPIC == "/drive_v9_shadow"
    assert CONTROL_SCAN_TOPIC == "/scan_control_hw"
    assert ISOLATED_GUARD_OUTPUT_TOPIC == "/v5_hw/ackermann_cmd"
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "target",
                default_value="hardware",
                description="Bounded first stage; only 'hardware' is accepted.",
            ),
            DeclareLaunchArgument(
                "stage",
                default_value="shadow",
                description="Bounded first stage; only 'shadow' is accepted.",
            ),
            DeclareLaunchArgument(
                "max_speed_mps",
                default_value=str(DEFAULT_MAX_SPEED_MPS),
                description="Candidate/guard cap: exactly 0.30, 0.60 or 1.20.",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
