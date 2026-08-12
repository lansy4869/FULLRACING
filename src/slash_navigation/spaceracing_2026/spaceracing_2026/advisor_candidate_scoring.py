"""Candidate scoring and lock logic for battle_fast2 global advisors."""

import math
from dataclasses import dataclass


@dataclass
class AdvisorSnapshot:
    valid: bool
    target_heading_local: float = 0.0
    desired_d: float = 0.0
    current_d: float = 0.0
    corridor_d_min: float = -0.35
    corridor_d_max: float = 0.35
    reference_speed: float = 0.0
    confidence: float = 1.0


@dataclass
class Candidate:
    candidate_id: int
    gap_id: int
    index: int
    angle: float
    predicted_d: float
    predicted_progress: float
    predicted_path_length: float = 0.0
    predicted_time: float = 1.0
    clearance: float = 1.0
    source: str = "gap"
    minimum_predicted_footprint_clearance: float = 1.0
    raceline_error: float = 0.0
    heading_error: float = 0.0
    terminal_speed: float = 0.0
    steering_rate_cost: float = 0.0
    steering_jerk_cost: float = 0.0
    advisor_gain_allowed: float = 0.0
    local_length_gain: float = 0.0
    identity_bucket: str = ""
    reference_index: int = -1


@dataclass
class GuidedCandidateConfig:
    lateral_offsets: tuple = (-0.18, 0.0, 0.18)
    clearance_threshold: float = 0.45
    vehicle_width: float = 0.29
    wheelbase: float = 0.33
    max_steering_angle: float = 0.4189
    max_steering_rate: float = 3.2
    max_heading_error: float = 0.65
    control_delay_s: float = 0.05
    rollout_horizon_s: float = 0.9
    rollout_dt_s: float = 0.05
    reference_index_jump_limit: int = 220
    scan_window_radius: int = 3


def wrap_angle(angle):
    return math.atan2(math.sin(float(angle)), math.cos(float(angle)))


def soft_deadzone(value, width):
    value = float(value)
    width = max(float(width), 0.0)
    if width <= 1e-9 or abs(value) >= width:
        return value
    x = abs(value) / width
    return math.copysign(value * x * x, value)


def _scan_index_for_angle(angle, scan_count):
    if scan_count <= 1:
        return 0
    idx = int(round(90.0 - float(angle) * 360.0 / math.pi))
    return max(0, min(scan_count - 1, idx))


def _clearance_for_angle(angle, scan_ranges, vehicle_width, window_radius=0):
    idx = _scan_index_for_angle(angle, len(scan_ranges))
    start = max(0, idx - int(window_radius))
    end = min(len(scan_ranges), idx + int(window_radius) + 1)
    values = [
        float(v)
        for v in scan_ranges[start:end]
        if math.isfinite(float(v)) and float(v) > 0.0
    ]
    if not values:
        return 0.0, idx
    value = min(values)
    return max(value - 0.5 * float(vehicle_width), 0.0), idx


def _rollout_metrics(angle, distance, current_speed, current_steering, cfg):
    target_steering = max(-cfg.max_steering_angle, min(cfg.max_steering_angle, float(angle)))
    horizon = max(float(cfg.rollout_horizon_s), float(cfg.rollout_dt_s))
    effective_time = max(horizon - float(cfg.control_delay_s), float(cfg.rollout_dt_s))
    steering_delta = target_steering - float(current_steering)
    steering_rate = abs(steering_delta) / effective_time
    if steering_rate > cfg.max_steering_rate + 1e-6:
        return None
    predicted_time = max(float(distance) / max(float(current_speed), 0.5), 0.0)
    return {
        "target_steering": target_steering,
        "steering_rate": steering_rate,
        "steering_jerk": steering_rate / max(float(cfg.rollout_dt_s), 1e-3),
        "predicted_time": predicted_time,
        "terminal_speed": float(current_speed),
    }


def generate_guided_candidates(
    preview_points,
    scan_ranges,
    cfg,
    current_speed,
    current_steering,
    previous_reference_index=None,
):
    candidates = []
    rejected = []
    scan_ranges = list(scan_ranges)
    next_id = 500
    for preview_i, point in enumerate(preview_points):
        local_x = float(point.get("local_x", 0.0))
        local_y = float(point.get("local_y", 0.0))
        heading_error = float(point.get("heading_error", 0.0))
        ref_idx = int(point.get("reference_index", -1))
        if local_x <= 0.05:
            rejected.append("behind_vehicle")
            continue
        if abs(heading_error) > float(cfg.max_heading_error):
            rejected.append("heading_infeasible")
            continue
        if previous_reference_index is not None and ref_idx >= 0:
            if abs(ref_idx - int(previous_reference_index)) > int(cfg.reference_index_jump_limit):
                rejected.append("reference_index_jump")
                continue
        distance = math.hypot(local_x, local_y)
        if distance <= 0.05:
            rejected.append("pf_or_odom_invalid")
            continue
        for offset in cfg.lateral_offsets:
            target_y = local_y + float(offset)
            angle = math.atan2(target_y, local_x)
            clearance, scan_idx = _clearance_for_angle(
                angle,
                scan_ranges,
                cfg.vehicle_width,
                window_radius=cfg.scan_window_radius,
            )
            if clearance < float(cfg.clearance_threshold):
                rejected.append("outside_safe_gap")
                continue
            rollout = _rollout_metrics(
                angle,
                distance,
                current_speed=current_speed,
                current_steering=current_steering,
                cfg=cfg,
            )
            if rollout is None:
                rejected.append("heading_infeasible")
                continue
            candidates.append(
                Candidate(
                    candidate_id=next_id,
                    gap_id=50 + preview_i,
                    index=scan_idx,
                    angle=angle,
                    predicted_d=target_y,
                    predicted_progress=max(0.0, local_x),
                    predicted_path_length=distance,
                    predicted_time=rollout["predicted_time"],
                    clearance=clearance,
                    source=f"global_preview_{preview_i}",
                    minimum_predicted_footprint_clearance=clearance,
                    raceline_error=abs(float(offset)),
                    heading_error=abs(heading_error),
                    terminal_speed=float(point.get("reference_speed", current_speed)),
                    steering_rate_cost=rollout["steering_rate"],
                    steering_jerk_cost=rollout["steering_jerk"],
                    advisor_gain_allowed=float(point.get("advisor_gain_allowed", 0.0)),
                    local_length_gain=float(point.get("local_length_gain", 0.0)),
                    identity_bucket="%d:%.2f" % (int(point.get("reference_index", -1)) // 4, float(offset)),
                    reference_index=ref_idx,
                )
            )
            next_id += 1
    return candidates, rejected


def filter_guided_candidates_against_base(
    base,
    guided_candidates,
    advisor,
    progress_margin=0.04,
    length_margin=0.015,
    allowed_rate_margin=0.12,
    allowed_jerk_margin=1.2,
    minimum_clearance=0.43,
    max_angle_delta_from_base=0.06,
):
    accepted = []
    rejected = {
        "advisor_gain_not_allowed": 0,
        "footprint_clearance": 0,
        "no_predicted_gain": 0,
        "steering_rate_limit": 0,
        "steering_jerk_limit": 0,
        "angle_delta_limit": 0,
    }
    base_clearance = min(
        float(base.clearance),
        float(base.minimum_predicted_footprint_clearance),
    )
    base_path_length = float(base.predicted_path_length or max(base.predicted_progress, 1e-3))
    for cand in guided_candidates:
        if float(cand.advisor_gain_allowed) <= 0.5:
            rejected["advisor_gain_not_allowed"] += 1
            continue
        cand_clearance = min(
            float(cand.clearance),
            float(cand.minimum_predicted_footprint_clearance),
        )
        if cand_clearance < max(float(minimum_clearance), base_clearance - 0.01):
            rejected["footprint_clearance"] += 1
            continue
        angle_delta = abs(wrap_angle(float(cand.angle) - float(base.angle)))
        if angle_delta > float(max_angle_delta_from_base):
            rejected["angle_delta_limit"] += 1
            continue
        progress_ok = float(cand.predicted_progress) > float(base.predicted_progress) + float(progress_margin)
        length_ok = float(cand.predicted_path_length) < base_path_length - float(length_margin)
        offline_gain_ok = float(cand.local_length_gain) > float(length_margin)
        if not (progress_ok and (length_ok or offline_gain_ok)):
            rejected["no_predicted_gain"] += 1
            continue
        if float(cand.steering_rate_cost) > float(base.steering_rate_cost) + float(allowed_rate_margin):
            rejected["steering_rate_limit"] += 1
            continue
        if float(cand.steering_jerk_cost) > float(base.steering_jerk_cost) + float(allowed_jerk_margin):
            rejected["steering_jerk_limit"] += 1
            continue
        accepted.append(cand)
    return accepted, rejected


def filter_candidates_by_safe_gap(candidates, safe_index_ranges):
    ranges = [(int(a), int(b)) for a, b in safe_index_ranges if int(b) >= int(a)]
    if not ranges:
        return list(candidates), {"outside_safe_gap": 0}
    kept = []
    rejected = {"outside_safe_gap": 0}
    for cand in candidates:
        idx = int(cand.index)
        if any(start <= idx <= end for start, end in ranges):
            kept.append(cand)
        else:
            rejected["outside_safe_gap"] += 1
    return kept, rejected


def candidate_cost(candidate, advisor):
    if not advisor.valid:
        return abs(float(candidate.angle)) + 0.05 * abs(int(candidate.index) - 90)
    heading_error = wrap_angle(candidate.angle - advisor.target_heading_local)
    lateral_error = float(candidate.predicted_d) - float(advisor.desired_d)
    current_error = float(advisor.current_d) - float(advisor.desired_d)
    candidate_error_abs = abs(lateral_error)
    current_error_abs = abs(current_error)
    corridor_violation = max(
        0.0,
        float(candidate.predicted_d) - float(advisor.corridor_d_max),
        float(advisor.corridor_d_min) - float(candidate.predicted_d),
    )
    recovery_penalty = 0.0
    if current_error_abs > 0.08 and candidate_error_abs > current_error_abs - 0.03:
        recovery_penalty = 1.0 * (candidate_error_abs - current_error_abs + 0.03)
    clearance_penalty = 0.0 if candidate.clearance >= 0.45 else (0.45 - candidate.clearance) * 8.0
    return (
        -0.85 * float(candidate.predicted_progress)
        + 2.2 * abs(heading_error)
        + 2.0 * candidate_error_abs
        + 10.0 * corridor_violation
        + recovery_penalty
        + 0.1 * max(float(candidate.predicted_time), 0.0)
        + clearance_penalty
        + 0.8 * max(0.0, 0.75 - float(candidate.minimum_predicted_footprint_clearance))
        + 0.8 * abs(float(candidate.raceline_error))
        + 0.15 * abs(float(candidate.steering_rate_cost))
        + 0.02 * abs(float(candidate.steering_jerk_cost))
        + 0.02 * abs(float(candidate.angle))
        - 0.5 * max(0.0, float(candidate.local_length_gain))
    )


def select_advisor_candidate(
    candidates,
    advisor,
    previous_candidate_id=None,
    previous_candidate_cost=None,
    hold_active=False,
    switch_hysteresis=0.2,
):
    if not candidates:
        raise ValueError("at least one candidate is required")
    costs = {cand.candidate_id: candidate_cost(cand, advisor) for cand in candidates}
    best = min(candidates, key=lambda cand: costs[cand.candidate_id])
    previous = next((cand for cand in candidates if cand.candidate_id == previous_candidate_id), None)
    switch_reason = "initial" if previous is None else "cost_improved"
    selected = best

    if previous is not None and hold_active:
        prev_cost = costs.get(previous.candidate_id)
        if previous_candidate_cost is not None:
            prev_cost = min(prev_cost, float(previous_candidate_cost))
        if costs[best.candidate_id] >= prev_cost - float(switch_hysteresis):
            selected = previous
            switch_reason = "hold_hysteresis"

    debug = {
        "selected_candidate_id": float(selected.candidate_id),
        "selected_gap_id": float(selected.gap_id),
        "selected_cost": float(costs[selected.candidate_id]),
        "best_candidate_id": float(best.candidate_id),
        "best_cost": float(costs[best.candidate_id]),
        "previous_candidate_id": float(previous_candidate_id if previous_candidate_id is not None else -1),
        "switch_reason": switch_reason,
        "candidate_count": float(len(candidates)),
    }
    return selected, debug
