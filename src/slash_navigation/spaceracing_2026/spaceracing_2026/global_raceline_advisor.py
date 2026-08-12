"""Pure helpers for global raceline projection and advisor state."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ReferenceState:
    valid: bool
    nearest_index: int = -1
    reference_index: int = -1
    current_s: float = 0.0
    current_d: float = 0.0
    reference_s: float = 0.0
    reference_d: float = 0.0
    reference_heading: float = 0.0
    heading_error: float = 0.0
    reference_distance: float = 0.0
    reference_behind_vehicle: bool = True
    desired_d: float = 0.0
    corridor_d_min: float = -0.2
    corridor_d_max: float = 0.2
    reference_curvature: float = 0.0
    reference_speed: float = 0.0
    braking_flag: float = 0.0
    confidence: float = 0.0


def wrap_angle(angle):
    return math.atan2(math.sin(float(angle)), math.cos(float(angle)))


def load_global_trajectory(path):
    rows = []
    with Path(path).open(newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delimiter = ";" if ";" in sample and "," not in sample.splitlines()[0] else ","
        reader = csv.DictReader(
            (row for row in f if not row.lstrip().startswith("#")),
            delimiter=delimiter,
        )
        for row in reader:
            rows.append(row)
    if len(rows) < 3:
        raise ValueError(f"global trajectory needs at least three rows: {path}")

    def col(*names, default=0.0):
        for name in names:
            if name in rows[0]:
                return np.asarray([float(r[name]) for r in rows], dtype=np.float64)
        return np.full(len(rows), float(default), dtype=np.float64)

    x = col("x", "x_m")
    y = col("y", "y_m")
    s = col("s", "s_m")
    if not np.any(s):
        diffs = np.diff(np.vstack((np.column_stack((x, y)), [x[0], y[0]])), axis=0)
        ds = np.linalg.norm(diffs, axis=1)
        s = np.r_[0.0, np.cumsum(ds[:-1])]
    yaw = col("yaw", "psi_rad")
    curvature = col("curvature", "kappa_radpm")
    v_ref = col("v_ref", "vx_mps", default=5.0)
    ax_ref = col("ax_ref", "ax_mps2")
    braking = col("braking_flag")
    left_clearance = col("left_clearance", default=0.6)
    right_clearance = col("right_clearance", default=0.6)
    footprint_clearance = col("footprint_clearance", default=0.6)
    d_from_centerline = col("d_from_centerline")
    d_from_a5 = col("d_from_A5", "d_from_a5")
    local_length_gain = col("local_length_gain")
    advisor_gain_allowed = col("advisor_gain_allowed")
    length = float(s[-1] + np.linalg.norm([x[0] - x[-1], y[0] - y[-1]]))
    return {
        "s": s,
        "x": x,
        "y": y,
        "yaw": yaw,
        "curvature": curvature,
        "v_ref": v_ref,
        "ax_ref": ax_ref,
        "braking_flag": braking,
        "left_clearance": left_clearance,
        "right_clearance": right_clearance,
        "footprint_clearance": footprint_clearance,
        "d_from_centerline": d_from_centerline,
        "d_from_a5": d_from_a5,
        "local_length_gain": local_length_gain,
        "advisor_gain_allowed": advisor_gain_allowed,
        "length": length,
    }


def _forward_index(traj, start_idx, lookahead_s):
    s = traj["s"]
    length = traj["length"]
    target_s = (float(s[start_idx]) + float(lookahead_s)) % length
    if target_s >= s[start_idx]:
        idx = int(np.searchsorted(s, target_s, side="left"))
    else:
        idx = int(np.searchsorted(s, target_s, side="left"))
    return int(idx % len(s))


def minimum_speed_in_window(traj, start_idx, window_s):
    """Return the most restrictive speed command ahead of start_idx."""
    v_ref = traj["v_ref"]
    idx = int(start_idx) % len(v_ref)
    if float(window_s) <= 1e-6:
        return float(v_ref[idx]), float(traj["braking_flag"][idx]), float(traj["curvature"][idx]), idx

    s = traj["s"]
    length = traj["length"]
    start_s = float(s[idx])
    ahead = (s - start_s) % length
    mask = ahead <= float(window_s)
    if not np.any(mask):
        return float(v_ref[idx]), float(traj["braking_flag"][idx]), float(traj["curvature"][idx]), idx

    indices = np.flatnonzero(mask)
    min_idx = int(indices[int(np.argmin(v_ref[indices]))])
    braking = float(np.max(traj["braking_flag"][indices]))
    return (
        float(v_ref[min_idx]),
        braking,
        float(traj["curvature"][min_idx]),
        min_idx,
    )


def project_pose_to_reference(traj, x, y, yaw, speed, lookahead_s=2.5, speed_preview_s=0.0):
    xy = np.column_stack((traj["x"], traj["y"]))
    pos = np.array([float(x), float(y)], dtype=np.float64)
    dists = np.linalg.norm(xy - pos, axis=1)
    nearest = int(np.argmin(dists))
    ref_idx = _forward_index(traj, nearest, lookahead_s)
    speed_cap, braking_flag, speed_curvature, _speed_idx = minimum_speed_in_window(
        traj, nearest, speed_preview_s
    )

    nearest_yaw = float(traj["yaw"][nearest])
    left = np.array([-math.sin(nearest_yaw), math.cos(nearest_yaw)])
    current_d = float(np.dot(pos - xy[nearest], left))

    ref_pos = xy[ref_idx]
    dx = float(ref_pos[0] - x)
    dy = float(ref_pos[1] - y)
    forward = np.array([math.cos(float(yaw)), math.sin(float(yaw))])
    reference_distance = math.hypot(dx, dy)
    behind = float(np.dot(np.array([dx, dy]), forward)) < -0.05
    heading_error = wrap_angle(float(traj["yaw"][ref_idx]) - float(yaw))
    min_clear = min(float(traj["left_clearance"][ref_idx]), float(traj["right_clearance"][ref_idx]))
    corridor_half = max(0.08, min(0.35, min_clear - 0.10))
    confidence = 0.0 if behind or reference_distance < 0.05 else 1.0
    return ReferenceState(
        valid=confidence > 0.5,
        nearest_index=nearest,
        reference_index=ref_idx,
        current_s=float(traj["s"][nearest]),
        current_d=current_d,
        reference_s=float(traj["s"][ref_idx]),
        reference_d=0.0,
        reference_heading=float(traj["yaw"][ref_idx]),
        heading_error=heading_error,
        reference_distance=reference_distance,
        reference_behind_vehicle=behind,
        desired_d=0.0,
        corridor_d_min=-corridor_half,
        corridor_d_max=corridor_half,
        reference_curvature=float(speed_curvature if speed_preview_s > 0.0 else traj["curvature"][ref_idx]),
        reference_speed=float(speed_cap if speed_preview_s > 0.0 else traj["v_ref"][ref_idx]),
        braking_flag=float(braking_flag if speed_preview_s > 0.0 else traj["braking_flag"][ref_idx]),
        confidence=confidence,
    )


def _forward_window(traj, start_idx, lookahead_s):
    s = traj["s"]
    length = traj["length"]
    start_s = float(s[int(start_idx) % len(s)])
    ahead = (s - start_s) % length
    return ahead <= max(float(lookahead_s), 0.0) + 1e-6


def preview_points_for_pose(traj, x, y, yaw, lookahead_distances=(2.5, 4.0, 5.5, 7.0)):
    xy = np.column_stack((traj["x"], traj["y"]))
    pos = np.array([float(x), float(y)], dtype=np.float64)
    dists = np.linalg.norm(xy - pos, axis=1)
    nearest = int(np.argmin(dists))
    cy = math.cos(float(yaw))
    sy = math.sin(float(yaw))
    previews = []
    for level, lookahead in enumerate(lookahead_distances):
        ref_idx = _forward_index(traj, nearest, float(lookahead))
        window = _forward_window(traj, nearest, float(lookahead))
        local_gain_values = traj.get("local_length_gain", np.zeros_like(traj["s"]))[window]
        gain_allowed_values = traj.get("advisor_gain_allowed", np.zeros_like(traj["s"]))[window]
        window_local_gain = float(np.max(local_gain_values)) if local_gain_values.size else 0.0
        window_gain_allowed = float(np.max(gain_allowed_values)) if gain_allowed_values.size else 0.0
        ref_pos = xy[ref_idx]
        dx = float(ref_pos[0] - x)
        dy = float(ref_pos[1] - y)
        local_x = cy * dx + sy * dy
        local_y = -sy * dx + cy * dy
        previews.append(
            {
                "lookahead_level": int(level),
                "lookahead_distance": float(lookahead),
                "local_x": float(local_x),
                "local_y": float(local_y),
                "heading_error": wrap_angle(float(traj["yaw"][ref_idx]) - float(yaw)),
                "reference_index": int(ref_idx),
                "reference_s": float(traj["s"][ref_idx]),
                "reference_speed": float(traj["v_ref"][ref_idx]),
                "local_length_gain": window_local_gain,
                "advisor_gain_allowed": window_gain_allowed,
                "footprint_clearance": float(traj.get("footprint_clearance", np.ones_like(traj["s"]))[ref_idx]),
                "d_from_centerline": float(traj.get("d_from_centerline", np.zeros_like(traj["s"]))[ref_idx]),
                "d_from_a5": float(traj.get("d_from_a5", np.zeros_like(traj["s"]))[ref_idx]),
            }
        )
    return previews


def state_to_array(state, stamp_age=0.0):
    return [
        1.0 if state.valid else 0.0,
        float(state.nearest_index),
        float(state.reference_index),
        float(state.current_s),
        float(state.current_d),
        float(state.reference_s),
        float(state.reference_d),
        float(state.reference_heading),
        float(state.heading_error),
        float(state.reference_distance),
        1.0 if state.reference_behind_vehicle else 0.0,
        float(state.desired_d),
        float(state.corridor_d_min),
        float(state.corridor_d_max),
        float(state.reference_curvature),
        float(state.reference_speed),
        float(state.braking_flag),
        float(state.confidence),
        float(stamp_age),
    ]
