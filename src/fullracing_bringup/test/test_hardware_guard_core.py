import math

from fullracing_bringup.hardware_guard_core import (
    Candidate,
    GuardConfig,
    GuardInputs,
    SteeringOutputConfig,
    SteeringOutputLimiter,
    evaluate_guard,
)


CONFIG = GuardConfig()


def inputs(**changes):
    values = dict(
        now_s=10.0,
        candidate=Candidate(speed_mps=1.2, steering_rad=0.1),
        candidate_received_s=9.9,
        scan_received_s=9.9,
        odom_received_s=9.9,
        joy_received_s=9.9,
        deadman_pressed=True,
    )
    values.update(changes)
    return GuardInputs(**values)


def test_initial_state_is_exact_zero_and_disarmed():
    decision = evaluate_guard(False, inputs(), CONFIG)
    assert not decision.allow
    assert (decision.speed_mps, decision.steering_rad) == (0.0, 0.0)
    assert decision.reason == "disarmed"


def test_fresh_evidence_and_deadman_authorize_only_inside_core():
    decision = evaluate_guard(True, inputs(), CONFIG)
    assert decision.allow
    assert decision.speed_mps == 1.2
    assert decision.steering_rad == 0.1


def test_hard_limits_reject_reverse_and_clamp_forward_candidate():
    decision = evaluate_guard(
        True,
        inputs(candidate=Candidate(speed_mps=3.2, steering_rad=-0.4189)),
        CONFIG,
    )
    assert decision.allow
    assert decision.speed_mps == 1.2
    assert decision.steering_rad == -0.22
    reverse = evaluate_guard(
        True,
        inputs(candidate=Candidate(-0.01, 0.0)),
        CONFIG,
    )
    assert not reverse.allow
    assert reverse.reason == "reverse_rejected"


def test_each_stale_or_released_input_stops_exactly():
    cases = (
        (inputs(deadman_pressed=False), "deadman_released"),
        (inputs(candidate_received_s=9.0), "candidate_stale"),
        (inputs(scan_received_s=9.0), "scan_stale"),
        (inputs(odom_received_s=9.0), "odom_stale"),
        (inputs(joy_received_s=9.0), "joy_stale"),
        (inputs(candidate=Candidate(math.nan, 0.0)), "candidate_non_finite"),
    )
    for guard_inputs, reason in cases:
        decision = evaluate_guard(True, guard_inputs, CONFIG)
        assert not decision.allow
        assert decision.reason == reason
        assert (decision.speed_mps, decision.steering_rad) == (0.0, 0.0)


def test_authorized_steering_is_interpolated_at_final_output_rate():
    limiter = SteeringOutputLimiter(
        SteeringOutputConfig(max_rate_radps=1.2, max_dt_s=0.025)
    )
    limiter.reset(10.0)
    decision = evaluate_guard(True, inputs( candidate=Candidate(1.2, 0.22)), CONFIG)
    first = limiter.apply(decision, 10.02)
    jittered = limiter.apply(decision, 11.0)
    assert math.isclose(first.steering_rad, 0.024, abs_tol=1.0e-12)
    assert math.isclose(jittered.steering_rad, 0.054, abs_tol=1.0e-12)


def test_guard_rejection_zeros_same_tick_and_discards_steering_history():
    limiter = SteeringOutputLimiter()
    limiter.reset(10.0)
    moving = limiter.apply(
        evaluate_guard(True, inputs(candidate=Candidate(1.2, 0.22)), CONFIG),
        10.02,
    )
    assert moving.steering_rad > 0.0
    stopped = limiter.apply(
        evaluate_guard(True, inputs(deadman_pressed=False), CONFIG),
        10.04,
    )
    assert not stopped.allow
    assert (stopped.speed_mps, stopped.steering_rad) == (0.0, 0.0)
    assert limiter.steering_rad == 0.0
