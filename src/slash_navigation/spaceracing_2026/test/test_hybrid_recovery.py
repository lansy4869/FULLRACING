import math
import sys
from pathlib import Path

import numpy as np
import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.hybrid_recovery import (
    HybridRecoveryConfig,
    select_hybrid_recovery,
)
from spaceracing_2026.reachability_core import ReachabilityConfig


def _reachability():
    return ReachabilityConfig(
        wheelbase=0.25,
        max_steer=0.42,
        steer_samples=43,
        max_speed=2.5,
        base_margin=0.10,
    )


def test_disabled_recovery_is_an_explicit_noop():
    result = select_hybrid_recovery(
        np.full(181, 8.0),
        -math.pi / 2.0,
        math.pi / 180.0,
        0.0,
        0.1,
        0.02,
        _reachability(),
        HybridRecoveryConfig(enabled=False),
    )

    assert not result.active
    assert result.speed_mps == 0.0
    assert result.steering_rad == 0.1
    assert result.reason == "disabled"


def test_open_corridor_selects_a_bounded_recovery_arc():
    result = select_hybrid_recovery(
        np.full(181, 8.0),
        -math.pi / 2.0,
        math.pi / 180.0,
        0.0,
        0.0,
        0.20,
        _reachability(),
        HybridRecoveryConfig(enabled=True, maximum_speed_mps=1.2),
    )

    assert result.active
    assert result.reason == "recovery_arc"
    assert 0.0 < result.speed_mps <= 1.2
    assert abs(result.steering_rad) <= 0.28 + 1.0e-12
    assert result.free_distance_m > 0.0


def test_large_steering_change_presteers_before_authorizing_motion(monkeypatch):
    from spaceracing_2026 import hybrid_recovery
    from spaceracing_2026.reachability_core import ReachabilityResult

    monkeypatch.setattr(
        hybrid_recovery,
        "select_reachable_gap",
        lambda **_kwargs: ReachabilityResult(
            valid=True,
            steer=0.40,
            speed=2.0,
            free_distance=2.0,
            min_clearance=0.2,
            unknown_ratio=0.0,
            score=1.0,
            reason="ok",
        ),
    )
    result = select_hybrid_recovery(
        np.full(181, 8.0),
        -math.pi / 2.0,
        math.pi / 180.0,
        0.0,
        0.0,
        0.02,
        _reachability(),
        HybridRecoveryConfig(enabled=True),
    )

    assert result.active
    assert result.reason == "recovery_presteer"
    assert result.speed_mps == 0.0
    assert math.isclose(result.steering_rad, 1.4 * 0.02)


def test_recovery_rejects_arc_below_its_independent_clearance_floor(monkeypatch):
    from spaceracing_2026 import hybrid_recovery
    from spaceracing_2026.reachability_core import ReachabilityResult

    monkeypatch.setattr(
        hybrid_recovery,
        "select_reachable_gap",
        lambda **_kwargs: ReachabilityResult(
            valid=True,
            steer=0.0,
            speed=1.0,
            free_distance=1.0,
            min_clearance=0.04,
            unknown_ratio=0.0,
            score=1.0,
            reason="ok",
        ),
    )
    result = select_hybrid_recovery(
        np.full(181, 8.0),
        -math.pi / 2.0,
        math.pi / 180.0,
        0.0,
        0.0,
        0.02,
        _reachability(),
        HybridRecoveryConfig(
            enabled=True,
            minimum_predicted_clearance_m=0.05,
        ),
    )

    assert not result.active
    assert result.reason == "recovery_clearance_below_minimum"
    assert result.speed_mps == 0.0


def test_safe_primary_command_is_a_bounded_candidate_when_no_arc_exists(monkeypatch):
    from spaceracing_2026 import hybrid_recovery
    from spaceracing_2026.reachability_core import ReachabilityResult

    monkeypatch.setattr(
        hybrid_recovery,
        "select_reachable_gap",
        lambda **_kwargs: ReachabilityResult(
            valid=False,
            steer=0.0,
            speed=0.0,
            free_distance=0.0,
            min_clearance=0.0,
            unknown_ratio=1.0,
            score=-math.inf,
            reason="no_reachable_arc",
        ),
    )
    result = select_hybrid_recovery(
        np.full(181, 8.0),
        -math.pi / 2.0,
        math.pi / 180.0,
        0.0,
        0.0,
        0.10,
        _reachability(),
        HybridRecoveryConfig(enabled=True),
        primary_steering_rad=0.10,
        primary_speed_mps=2.5,
        primary_minimum_clearance_m=0.12,
        primary_front_clearance_m=1.5,
    )

    assert result.active
    assert result.reason == "primary_fallback"
    assert result.steering_rad == pytest.approx(0.10)
    assert result.speed_mps == pytest.approx(1.20)
    assert result.minimum_clearance_m == pytest.approx(0.12)


def test_primary_fallback_preserves_the_already_selected_battle_steering(monkeypatch):
    from spaceracing_2026 import hybrid_recovery
    from spaceracing_2026.reachability_core import ReachabilityResult

    monkeypatch.setattr(
        hybrid_recovery,
        "select_reachable_gap",
        lambda **_kwargs: ReachabilityResult(
            valid=False,
            steer=0.0,
            speed=0.0,
            free_distance=0.0,
            min_clearance=0.0,
            unknown_ratio=1.0,
            score=-math.inf,
            reason="no_reachable_arc",
        ),
    )
    result = select_hybrid_recovery(
        np.full(181, 8.0),
        -math.pi / 2.0,
        math.pi / 180.0,
        0.0,
        0.0,
        0.02,
        _reachability(),
        HybridRecoveryConfig(enabled=True),
        primary_steering_rad=0.40,
        primary_speed_mps=1.0,
        primary_minimum_clearance_m=0.10,
        primary_front_clearance_m=1.0,
    )

    assert result.reason == "primary_fallback"
    assert result.steering_rad == pytest.approx(0.40)
    assert result.speed_mps == pytest.approx(1.0)


def test_alternative_must_improve_clearance_before_replacing_primary(monkeypatch):
    from spaceracing_2026 import hybrid_recovery
    from spaceracing_2026.reachability_core import ReachabilityResult

    monkeypatch.setattr(
        hybrid_recovery,
        "select_reachable_gap",
        lambda **_kwargs: ReachabilityResult(
            valid=True,
            steer=0.30,
            speed=1.5,
            free_distance=2.0,
            min_clearance=0.12,
            unknown_ratio=0.0,
            score=2.0,
            reason="ok",
        ),
    )
    result = select_hybrid_recovery(
        np.full(181, 8.0),
        -math.pi / 2.0,
        math.pi / 180.0,
        0.0,
        0.0,
        0.10,
        _reachability(),
        HybridRecoveryConfig(
            enabled=True,
            alternative_clearance_improvement_m=0.05,
        ),
        primary_steering_rad=0.05,
        primary_speed_mps=2.0,
        primary_minimum_clearance_m=0.10,
        primary_front_clearance_m=1.0,
    )

    assert result.active
    assert result.reason == "primary_fallback"
    assert result.steering_rad == pytest.approx(0.05)


def test_clearer_alternative_replaces_primary(monkeypatch):
    from spaceracing_2026 import hybrid_recovery
    from spaceracing_2026.reachability_core import ReachabilityResult

    monkeypatch.setattr(
        hybrid_recovery,
        "select_reachable_gap",
        lambda **_kwargs: ReachabilityResult(
            valid=True,
            steer=0.20,
            speed=1.5,
            free_distance=2.0,
            min_clearance=0.20,
            unknown_ratio=0.0,
            score=2.0,
            reason="ok",
        ),
    )
    result = select_hybrid_recovery(
        np.full(181, 8.0),
        -math.pi / 2.0,
        math.pi / 180.0,
        0.0,
        0.0,
        1.0,
        _reachability(),
        HybridRecoveryConfig(
            enabled=True,
            alternative_clearance_improvement_m=0.05,
        ),
        primary_steering_rad=0.05,
        primary_speed_mps=2.0,
        primary_minimum_clearance_m=0.10,
        primary_front_clearance_m=1.0,
    )

    assert result.active
    assert result.reason == "recovery_arc"
    assert result.steering_rad == pytest.approx(0.20)


def test_recovery_scan_stride_preserves_angles_while_reducing_work(monkeypatch):
    from spaceracing_2026 import hybrid_recovery
    from spaceracing_2026.reachability_core import ReachabilityResult

    observed = {}

    def fake_select(**kwargs):
        observed.update(kwargs)
        return ReachabilityResult(
            valid=False,
            steer=0.0,
            speed=0.0,
            free_distance=0.0,
            min_clearance=0.0,
            unknown_ratio=1.0,
            score=-math.inf,
            reason="no_reachable_arc",
        )

    monkeypatch.setattr(hybrid_recovery, "select_reachable_gap", fake_select)
    select_hybrid_recovery(
        np.full(181, 8.0),
        -math.pi / 2.0,
        math.pi / 180.0,
        0.0,
        0.0,
        0.02,
        _reachability(),
        HybridRecoveryConfig(enabled=True, scan_stride=2),
    )

    assert len(observed["ranges"]) == 91
    assert observed["angle_min"] == pytest.approx(-math.pi / 2.0)
    assert observed["angle_increment"] == pytest.approx(2.0 * math.pi / 180.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maximum_speed_mps": -0.1},
        {"minimum_predicted_clearance_m": -0.1},
        {"maximum_steering_rate_radps": float("nan")},
        {"primary_fallback_minimum_clearance_m": -0.1},
        {"alternative_clearance_improvement_m": -0.1},
        {"scan_stride": 0},
        {"scan_stride": 1.5},
    ],
)
def test_recovery_config_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        HybridRecoveryConfig(**kwargs)
