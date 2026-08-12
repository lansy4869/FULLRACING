from pathlib import Path

import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


ZERO_COMMAND_TOPICS = {
    "/scan": "sensor_msgs/msg/LaserScan",
    "/odom": "nav_msgs/msg/Odometry",
    "/drive_vda_shadow": "ackermann_msgs/msg/AckermannDriveStamped",
    "/f1tenth_gym/experiment_status": "vda_rhp_msgs/msg/ExperimentStatus",
    "/vda_benchmark/ground_truth/odom": "nav_msgs/msg/Odometry",
}


def load_yaml(name):
    path = PACKAGE_ROOT / "config" / name
    return yaml.safe_load(path.read_text())


def test_bag_topics_has_exact_typed_zero_command_evidence_map():
    config = load_yaml("bag_topics.yaml")

    assert config["version"] == 1
    assert (
        config["methods"]["battle_fast2_download_baseline"]
        == ZERO_COMMAND_TOPICS
    )
    assert (
        config["methods"]["mapless_rh_highspeed_hybrid"]
        == ZERO_COMMAND_TOPICS
    )
    assert (
        config["methods"]["mapless_rh_highspeed_hybrid_fresh"]
        == ZERO_COMMAND_TOPICS
    )
    continuous_topics = dict(ZERO_COMMAND_TOPICS)
    continuous_topics.update(
        {
            "/battle_fast2/adaptive_speed_debug": (
                "std_msgs/msg/Float32MultiArray"
            ),
            "/mapless_rh/continuous_state": (
                "std_msgs/msg/Float32MultiArray"
            ),
        }
    )
    assert config["methods"]["mapless_rh_continuous_v8"] == continuous_topics
    assert config["methods"]["zero_command"] == ZERO_COMMAND_TOPICS
    assert config["methods"]
    for method, topics in config["methods"].items():
        assert method
        assert topics
        assert all(name.startswith("/") for name in topics)
        assert all("/msg/" in type_name for type_name in topics.values())


def test_future_method_topic_profiles_freeze_debug_and_committed_evidence():
    methods = load_yaml("bag_topics.yaml")["methods"]
    functional_extra = {
        "/vda_rhp/planner_debug": "vda_rhp_msgs/msg/PlannerDebug",
        "/vda_rhp/planner_profiling": "vda_rhp_msgs/msg/PlannerProfiling",
        "/vda_rhp/committed_trajectory": "nav_msgs/msg/Path",
    }

    assert methods["rhp_2025_functional"] == {
        **ZERO_COMMAND_TOPICS,
        **functional_extra,
    }
    assert methods["vda_rhp_full"] == {
        **ZERO_COMMAND_TOPICS,
        **functional_extra,
        "/vda_rhp/temporal_corridor": "vda_rhp_msgs/msg/TemporalCorridor",
    }


def test_rosbag_qos_freezes_scan_as_best_effort_volatile_keep_last():
    config = load_yaml("rosbag_qos.yaml")

    assert config["/scan"] == {
        "reliability": "best_effort",
        "durability": "volatile",
        "history": "keep_last",
        "depth": 10,
    }


def test_gates_freeze_foundation_and_future_method_thresholds_with_provenance():
    path = PACKAGE_ROOT / "config" / "gates.yaml"
    raw = path.read_text()
    config = yaml.safe_load(raw)

    assert raw.count("# Provenance:") >= 2
    assert "2026-07-13-vda-rhp-mapless-racing-design.md" in raw
    assert "2026-07-13-vda-rhp-04-evaluation-deployment.md" in raw
    assert config["version"] == 1
    assert config["foundation"]["required_topics_profile"] == "zero_command"
    assert config["foundation"]["metrics"] == {
        "minimum_clearance_m": {"minimum": 0.43, "required": True},
    }

    future = config["future_vda_rhp"]["metrics"]
    assert config["future_vda_rhp"]["required_topics_profile"] == "vda_rhp_full"
    assert future["minimum_clearance_m"]["minimum"] == 0.43
    assert future["candidate_feasible_rate"]["minimum"] == 0.90
    assert future["commit_handoff_discontinuity_p95_m"] == {
        "maximum": 0.10,
        "required": True,
    }
    assert future["committed_coverage"]["minimum"] == 0.95
    assert future["fallback_rate"]["maximum"] == 0.05
    assert future["emergency_brake_rate"]["maximum"] == 0.02
    assert future["lateral_error_rms_m"]["maximum"] == 0.08
    assert "planner_latency_p99_s" not in future
    assert future["tracking_error_valid_rate"]["minimum"] == 0.95
    assert future["mpc_success_rate"]["minimum"] == 0.95
    assert future["mpc_solve_p95_s"] == {
        "maximum": 0.125,
        "maximum_inclusive": False,
        "required": True,
    }
    assert future["mpc_internal_deadline_miss_rate"] == {
        "maximum": 0.01,
        "maximum_inclusive": False,
        "required": True,
    }
    assert future["deadline_miss_rate"] == {
        "maximum": 0.01,
        "maximum_inclusive": False,
        "required": True,
    }
    assert future["scan_age_slope_s_per_s"] == {
        "minimum": -0.01,
        "maximum": 0.01,
        "required": True,
    }
    assert future["odom_age_slope_s_per_s"] == future[
        "scan_age_slope_s_per_s"
    ]


def test_package_metadata_has_offline_dependencies_and_no_rosbag2_py():
    package_xml = (PACKAGE_ROOT / "package.xml").read_text()
    setup_py = (PACKAGE_ROOT / "setup.py").read_text()

    assert "rosbag2_py" not in package_xml
    assert "rosbag2_py" not in setup_py
    assert "<exec_depend>ament_index_python</exec_depend>" in package_xml
    assert "<exec_depend>vda_rhp_core</exec_depend>" in package_xml
    assert "<exec_depend>rosidl_runtime_py</exec_depend>" in package_xml
    assert "<exec_depend>python3-numpy</exec_depend>" in package_xml
    assert "<exec_depend>python3-pil</exec_depend>" in package_xml
    assert "<exec_depend>python3-scipy</exec_depend>" in package_xml
    assert '"Pillow"' in setup_py
    assert 'Path("config/cases/mco_battle_fast2_baseline_lap.yaml")' in setup_py
    assert 'Path("config/cases/mco_mapless_rh_local_time_gain_lap.yaml")' in setup_py
