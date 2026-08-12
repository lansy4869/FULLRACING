"""Pure functional adapter for BDEvan5 FollowTheGap.

Behavior provenance
-------------------
This module is behavior-derived from ``BDEvan5/f1tenth_benchmarks`` at
commit ``c9730789dd0fa85fc18dd4b600c5246e134ebe22``:

* ``f1tenth_benchmarks/mapless_racing/FollowTheGap.py``
  (SHA256 ``ff306511c431a280ddfbddd178fa6057f92d25586bdd39b8121b821b6b6904dd``)
* ``params/FollowTheGap.yaml``
  (SHA256 ``c09778f02bfa2e28ff5de821694726e23bd27c5f8aecf6e99a361d681feb64c4``)

The upstream work is licensed under Apache-2.0.  A copy of that license is
installed with this package and the repository attribution is recorded in
``docs/research/vda_rhp/THIRD_PARTY_NOTICES.md``.

MODIFICATION NOTICE (SpaceRacing, 2026-08-09)
------------------------------------------------
The upstream class was rewritten as a dependency-free pure function with a
typed result.  This adapter adds strict 1080-beam/4.7-radian sensor-contract
checks and fail-closed behavior for empty, non-finite, malformed, and no-gap
observations.  It does not import the upstream project or its BasePlanner.

The intentionally preserved upstream behavior is sometimes misnamed
"maximum gap": it scans contiguous positive slices in reverse and selects the
first slice whose length is *strictly greater* than ``safe_threshold``.  It
does not compare the lengths of all qualifying slices.
"""

from dataclasses import dataclass
import math
from typing import Sequence, Tuple

import numpy as np


METHOD_ID = "bdevan5_ftg_functional"
UPSTREAM_COMMIT = "c9730789dd0fa85fc18dd4b600c5246e134ebe22"
UPSTREAM_SOURCE_SHA256 = (
    "ff306511c431a280ddfbddd178fa6057f92d25586bdd39b8121b821b6b6904dd"
)
UPSTREAM_PARAMS_SHA256 = (
    "c09778f02bfa2e28ff5de821694726e23bd27c5f8aecf6e99a361d681feb64c4"
)


@dataclass(frozen=True)
class Bdevan5FtgConfig:
    """Pinned upstream parameters plus the explicit scan metadata contract."""

    expected_beam_count: int = 1080
    expected_field_of_view_rad: float = 4.7
    field_of_view_tolerance_rad: float = 1.0e-3
    crop_beams_each_side: int = 135
    preprocess_conv_size: int = 3
    best_point_conv_size: int = 80
    max_lidar_dist_m: float = 10.0
    bubble_radius_beams: int = 160
    safe_threshold_beams: int = 5
    fast_speed_mps: float = 5.0
    straights_speed_mps: float = 5.0
    corners_speed_mps: float = 3.0
    straights_steering_angle_rad: float = 0.174
    fast_steering_angle_rad: float = 0.0785
    maximum_steering_angle_rad: float = 0.4

    def __post_init__(self) -> None:
        integer_fields = (
            "expected_beam_count",
            "crop_beams_each_side",
            "preprocess_conv_size",
            "best_point_conv_size",
            "bubble_radius_beams",
            "safe_threshold_beams",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError("{} must be a positive integer".format(name))
        if self.expected_beam_count <= 2 * self.crop_beams_each_side:
            raise ValueError("crop removes the complete expected scan")
        if self.preprocess_conv_size > (
            self.expected_beam_count - 2 * self.crop_beams_each_side
        ):
            raise ValueError("preprocess window exceeds the cropped scan")
        for name in (
            "expected_field_of_view_rad",
            "field_of_view_tolerance_rad",
            "max_lidar_dist_m",
            "fast_speed_mps",
            "straights_speed_mps",
            "corners_speed_mps",
            "straights_steering_angle_rad",
            "fast_steering_angle_rad",
            "maximum_steering_angle_rad",
        ):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError("{} must be numeric".format(name))
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError("{} must be finite and positive".format(name))
        if self.fast_steering_angle_rad >= self.straights_steering_angle_rad:
            raise ValueError("speed steering thresholds must be strictly ordered")


@dataclass(frozen=True)
class Bdevan5FtgResult:
    """Finite command and trace evidence for one scan evaluation."""

    valid: bool
    reason: str
    steering_angle_rad: float
    speed_mps: float
    closest_processed_index: int = -1
    bubble_start_index: int = -1
    bubble_stop_index: int = -1
    gap_start_index: int = -1
    gap_stop_index: int = -1
    target_processed_index: int = -1


def _failure(reason: str) -> Bdevan5FtgResult:
    return Bdevan5FtgResult(
        valid=False,
        reason=str(reason),
        steering_angle_rad=0.0,
        speed_mps=0.0,
    )


def _positive_slices(values: np.ndarray) -> Tuple[Tuple[int, int], ...]:
    """Return exact contiguous slices corresponding to upstream unmasked data."""

    positive = np.asarray(values != 0.0, dtype=np.bool_)
    padded = np.concatenate(
        (np.asarray((False,), dtype=np.bool_), positive,
         np.asarray((False,), dtype=np.bool_))
    )
    transitions = np.flatnonzero(padded[1:] != padded[:-1])
    return tuple(
        (int(start), int(stop))
        for start, stop in transitions.reshape(-1, 2)
    )


def evaluate_bdevan5_ftg(
    ranges: Sequence[float],
    field_of_view_rad: float,
    config: Bdevan5FtgConfig = Bdevan5FtgConfig(),
) -> Bdevan5FtgResult:
    """Evaluate one pinned FollowTheGap observation.

    A valid result preserves the reviewed upstream preprocessing, bubble,
    rightmost-qualifying-gap, smoothed-target, steering, and speed-tier
    behavior.  Invalid sensor evidence always returns the same finite zero
    command and never attempts to salvage or impute missing beams.
    """

    if not isinstance(config, Bdevan5FtgConfig):
        raise TypeError("config must be Bdevan5FtgConfig")
    try:
        observed_fov = float(field_of_view_rad)
    except (TypeError, ValueError, OverflowError):
        return _failure("invalid_field_of_view")
    if not math.isfinite(observed_fov):
        return _failure("nonfinite_field_of_view")
    if not math.isclose(
        observed_fov,
        float(config.expected_field_of_view_rad),
        rel_tol=0.0,
        abs_tol=float(config.field_of_view_tolerance_rad),
    ):
        return _failure("field_of_view_mismatch")

    try:
        scan = np.asarray(ranges, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return _failure("malformed_scan")
    if scan.ndim != 1 or scan.size == 0:
        return _failure("empty_or_nondimensional_scan")
    if int(scan.size) != config.expected_beam_count:
        return _failure("beam_count_mismatch")
    if not bool(np.all(np.isfinite(scan))):
        return _failure("nonfinite_scan")

    crop = config.crop_beams_each_side
    processed = np.asarray(scan[crop:-crop], dtype=np.float64).copy()
    kernel = np.ones(config.preprocess_conv_size, dtype=np.float64)
    processed = np.convolve(processed, kernel, mode="same") / float(
        config.preprocess_conv_size
    )
    processed = np.clip(processed, 0.0, config.max_lidar_dist_m)
    if processed.size == 0 or not bool(np.all(np.isfinite(processed))):
        return _failure("invalid_preprocessed_scan")

    closest = int(np.argmin(processed))
    bubble_start = max(0, closest - config.bubble_radius_beams)
    bubble_stop = closest + config.bubble_radius_beams
    if bubble_stop >= int(processed.size):
        # Preserve the upstream exclusive-stop/off-by-one behavior exactly.
        bubble_stop = int(processed.size) - 1
    processed[bubble_start:bubble_stop] = 0.0

    gap = None
    for start, stop in reversed(_positive_slices(processed)):
        if stop - start > config.safe_threshold_beams:
            gap = (start, stop)
            break
    if gap is None:
        return _failure("no_qualifying_gap")
    gap_start, gap_stop = gap

    target_kernel = np.ones(config.best_point_conv_size, dtype=np.float64)
    target_profile = np.convolve(
        processed[gap_start:gap_stop], target_kernel, mode="same"
    ) / float(config.best_point_conv_size)
    if target_profile.size == 0 or not bool(np.all(np.isfinite(target_profile))):
        return _failure("invalid_target_profile")
    target = int(np.argmax(target_profile)) + gap_start
    if target < 0 or target >= int(processed.size):
        return _failure("target_out_of_bounds")

    # This is deliberately 2*pi/raw_beam_count, not LaserScan.angle_increment:
    # it is the exact reviewed upstream steering convention.
    radians_per_element = (2.0 * math.pi) / float(scan.size)
    lidar_angle = (
        float(target) - (float(processed.size) / 2.0)
    ) * radians_per_element
    steering = lidar_angle / 2.0
    steering = float(
        np.clip(
            steering,
            -config.maximum_steering_angle_rad,
            config.maximum_steering_angle_rad,
        )
    )
    magnitude = abs(steering)
    if magnitude > config.straights_steering_angle_rad:
        speed = float(config.corners_speed_mps)
    elif magnitude > config.fast_steering_angle_rad:
        speed = float(config.straights_speed_mps)
    else:
        speed = float(config.fast_speed_mps)
    if not math.isfinite(steering) or not math.isfinite(speed):
        return _failure("nonfinite_command")

    return Bdevan5FtgResult(
        valid=True,
        reason="selected_rightmost_qualifying_gap",
        steering_angle_rad=steering,
        speed_mps=speed,
        closest_processed_index=closest,
        bubble_start_index=bubble_start,
        bubble_stop_index=bubble_stop,
        gap_start_index=gap_start,
        gap_stop_index=gap_stop,
        target_processed_index=target,
    )


__all__ = (
    "Bdevan5FtgConfig",
    "Bdevan5FtgResult",
    "METHOD_ID",
    "UPSTREAM_COMMIT",
    "UPSTREAM_PARAMS_SHA256",
    "UPSTREAM_SOURCE_SHA256",
    "evaluate_bdevan5_ftg",
)
