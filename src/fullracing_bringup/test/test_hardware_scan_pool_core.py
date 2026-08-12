import math

import pytest

from fullracing_bringup.hardware_scan_pool_core import (
    conservative_angular_min_pool,
)


def test_radius_one_is_current_frame_three_bin_minimum():
    pooled, changed = conservative_angular_min_pool(
        [math.inf, 2.0, math.inf, 1.0, math.inf],
        radius_bins=1,
        wraparound=False,
    )
    assert pooled == [2.0, 2.0, 1.0, 1.0, 1.0]
    assert changed == 3


def test_pool_never_increases_or_removes_a_finite_positive_return():
    source = [3.0, math.inf, 1.0, 2.0, math.inf]
    pooled, _changed = conservative_angular_min_pool(source, radius_bins=1)
    for before, after in zip(source, pooled):
        if math.isfinite(before) and before > 0.0:
            assert math.isfinite(after)
            assert 0.0 < after <= before
    assert min(value for value in pooled if math.isfinite(value)) == 1.0


def test_pool_wraps_full_circle_without_temporal_state():
    first, changed = conservative_angular_min_pool(
        [1.0, math.inf, math.inf, math.inf],
        radius_bins=1,
        wraparound=True,
    )
    second, _ = conservative_angular_min_pool(
        [math.inf, math.inf, 2.0, math.inf],
        radius_bins=1,
        wraparound=True,
    )
    assert first == [1.0, 1.0, math.inf, 1.0]
    assert changed == 2
    assert second == [math.inf, 2.0, 2.0, 2.0]


def test_zero_and_negative_conservative_cues_are_not_increased():
    pooled, _changed = conservative_angular_min_pool(
        [1.0, 0.0, -1.0, math.inf],
        radius_bins=1,
        wraparound=False,
    )
    assert pooled[1:3] == [0.0, -1.0]


@pytest.mark.parametrize("radius", [-1, 0.5, True, math.nan, "bad"])
def test_invalid_radius_is_rejected(radius):
    with pytest.raises((ValueError, OverflowError)):
        conservative_angular_min_pool([1.0], radius_bins=radius)
