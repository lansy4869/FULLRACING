"""ROS-glue tests for the v8-authoritative asynchronous SN-LPTG shadow."""

import math
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from spaceracing_2026.mapless_rh_continuous_node import (  # noqa: E402
    ContinuousMaplessRhNode,
)
from spaceracing_2026.mapless_rh_sn_lptg_async_shadow_node import (  # noqa: E402
    AsyncShadowFrameContext,
    AsyncShadowSnLptgMaplessRhNode,
    METHOD_ID,
)
from spaceracing_2026.mapless_rh_sn_lptg_node import (  # noqa: E402
    ConsecutiveSnLptgGate,
    STATE_FIELD_COUNT,
    STATE_SCHEMA_VERSION,
)
from spaceracing_2026.sn_lptg import SnLptgConfig  # noqa: E402
from spaceracing_2026.sn_lptg_residual_exposure import (  # noqa: E402
    LeakyResidualYawExposureGate,
)
from spaceracing_2026.sn_lptg_shadow import (  # noqa: E402
    SnLptgShadowJob,
    run_sn_lptg_shadow_job,
)


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class _Clock:
    def __init__(self, nanoseconds):
        self.nanoseconds = int(nanoseconds)

    def now(self):
        return SimpleNamespace(nanoseconds=self.nanoseconds)


class _Worker:
    def __init__(self):
        self.disabled = False
        self.submitted = []
        self.bound = []

    def submit(self, job):
        self.submitted.append(job)
        return True, "submitted"

    def bind_context(self, job, context):
        self.bound.append((job, context))
        return True


def _drive(steering=0.10, speed=2.0):
    return SimpleNamespace(
        drive=SimpleNamespace(
            steering_angle=float(steering),
            speed=float(speed),
        )
    )


def _job(config=None):
    return SnLptgShadowJob(
        authorization_epoch=0,
        evidence_sequence=7,
        selected_gap_index=88,
        selected_is_latest=False,
        source_stamp_ns=900_000_000,
        receipt_stamp_ns=1_000_000_000,
        submit_stamp_ns=1_005_000_000,
        ranges=(math.inf,) * 181,
        angle_min_rad=-math.pi / 2.0,
        angle_increment_rad=math.pi / 180.0,
        range_min_m=0.05,
        range_max_m=12.0,
        receipt_age_s=0.005,
        base_steering_rad=0.10,
        target_heading_rad=0.12,
        previous_steering_rad=0.09,
        parent_speed_mps=2.0,
        measured_speed_mps=1.9,
        allowed_steering_interval_rad=(-0.22, 0.22),
        config=config or SnLptgConfig(compute_budget_ms=1000.0),
    )


def test_v11_is_an_additive_v8_shadow_identity_and_entrypoint_exists():
    assert METHOD_ID == "mapless_rh_sn_lptg_async_shadow_v11"
    assert issubclass(AsyncShadowSnLptgMaplessRhNode, ContinuousMaplessRhNode)
    setup_source = (PACKAGE_ROOT / "setup.py").read_text()
    assert (
        "mapless_rh_sn_lptg_async_shadow = "
        "spaceracing_2026.mapless_rh_sn_lptg_async_shadow_node:main"
    ) in setup_source


def test_adaptive_hook_submits_shadow_but_command_strictly_uses_v8_parent(
    monkeypatch,
):
    node = AsyncShadowSnLptgMaplessRhNode.__new__(
        AsyncShadowSnLptgMaplessRhNode
    )
    worker = _Worker()
    job = _job()
    node._sn_worker = worker
    node._sn_frame_sequence = 9
    node._sn_current_submission = None
    node.last_adaptive_stamp_ns = 1
    node._captured_adaptive_result = None
    node._captured_recovery = None
    node._poll_worker_ready = lambda: True
    node._harvest_completed = lambda: False
    node._make_shadow_job = lambda *_args: job
    observed = []

    def parent(instance, data, raw_ranges, drive_msg):
        observed.append(
            (drive_msg.drive.steering_angle, drive_msg.drive.speed)
        )
        instance.last_adaptive_stamp_ns = 2
        instance._captured_adaptive_result = SimpleNamespace(
            candidate_valid=True
        )
        instance._captured_recovery = SimpleNamespace(active=False)
        drive_msg.drive.steering_angle = 0.115
        drive_msg.drive.speed = 1.8
        return drive_msg

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        parent,
    )
    command = _drive()
    returned = node.apply_adaptive_speed_schedule(None, (), command)

    assert observed == [(pytest.approx(0.10), pytest.approx(2.0))]
    assert returned is command
    assert returned.drive.steering_angle == pytest.approx(0.115)
    assert returned.drive.speed == pytest.approx(1.8)
    assert worker.submitted == [job]
    assert node._sn_current_submission["steering_after_parent"] == pytest.approx(
        0.115
    )


def test_disabled_faulted_worker_cannot_change_or_block_parent_command(
    monkeypatch,
):
    node = AsyncShadowSnLptgMaplessRhNode.__new__(
        AsyncShadowSnLptgMaplessRhNode
    )
    worker = _Worker()
    worker.disabled = True
    node._sn_worker = worker
    node._sn_current_submission = None
    node.last_adaptive_stamp_ns = 1
    node._poll_worker_ready = lambda: False
    node._harvest_completed = lambda: False
    node._make_shadow_job = lambda *_args: pytest.fail(
        "a disabled worker must receive no job"
    )

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_adaptive_speed_schedule",
        lambda _instance, _data, _raw_ranges, drive_msg: drive_msg,
    )
    command = _drive(0.17, 1.6)
    returned = node.apply_adaptive_speed_schedule(None, (), command)

    assert returned is command
    assert returned.drive.steering_angle == pytest.approx(0.17)
    assert returned.drive.speed == pytest.approx(1.6)
    assert worker.submitted == []


def test_predictive_hook_observes_limited_final_but_does_not_modify_v8_output(
    monkeypatch,
):
    node = AsyncShadowSnLptgMaplessRhNode.__new__(
        AsyncShadowSnLptgMaplessRhNode
    )
    worker = _Worker()
    job = _job()
    node._sn_worker = worker
    node.command_steering_limit = 0.22
    node._sn_last_final_steering = 0.0
    node._sn_current_submission = {
        "job": job,
        "frame_sequence": 9,
        "base_steering": 0.10,
        "input_speed": 2.0,
        "parent_evaluated": True,
        "parent_candidate_valid": True,
        "parent_recovery": False,
        "steering_after_parent": 0.115,
        "speed_after_parent": 1.8,
    }
    harvested = []
    node._harvest_completed = lambda: harvested.append(True)

    def parent(_instance, _data, _raw_ranges, drive_msg):
        drive_msg.drive.steering_angle = 0.31
        drive_msg.drive.speed = 1.6
        return drive_msg

    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "apply_predictive_shield",
        parent,
    )
    command = _drive(0.115, 1.8)
    returned = node.apply_predictive_shield(None, (), command)

    # The inherited Battle callback applies its ordinary command limit after
    # this hook.  v11 only records that eventual value and returns v8 untouched.
    assert returned.drive.steering_angle == pytest.approx(0.31)
    assert returned.drive.speed == pytest.approx(1.6)
    assert node._sn_last_final_steering == pytest.approx(0.22)
    assert len(worker.bound) == 1
    context = worker.bound[0][1]
    assert isinstance(context, AsyncShadowFrameContext)
    assert context.final_steering_rad == pytest.approx(0.22)
    assert context.final_speed_mps == pytest.approx(1.6)
    assert harvested == [True]


def test_worker_warmup_poll_never_waits_in_a_control_callback():
    class _ReadyFuture:
        def __init__(self):
            self.ready = False
            self.result_calls = 0

        def done(self):
            return self.ready

        def result(self):
            self.result_calls += 1

    class _ExecutorForReady:
        def submit(self, *_args):
            raise AssertionError("readiness polling must not submit")

    class _Logger:
        def info(self, _message):
            pass

    future = _ReadyFuture()
    node = AsyncShadowSnLptgMaplessRhNode.__new__(
        AsyncShadowSnLptgMaplessRhNode
    )
    node._sn_worker = None
    node._sn_worker_ready_future = future
    node._sn_executor = _ExecutorForReady()
    node.get_logger = lambda: _Logger()

    assert not node._poll_worker_ready()
    assert future.result_calls == 0
    future.ready = True
    assert node._poll_worker_ready()
    assert future.result_calls == 1
    assert node._sn_worker is not None


def test_delayed_schema14_shadow_binds_submission_frame_and_total_worker_time():
    config = SnLptgConfig(compute_budget_ms=1000.0)
    job = _job(config)
    result = run_sn_lptg_shadow_job(job)
    context = AsyncShadowFrameContext(
        frame_sequence=9,
        base_steering_rad=job.base_steering_rad,
        input_speed_mps=job.parent_speed_mps,
        evidence_sequence=job.evidence_sequence,
        selected_gap_index=job.selected_gap_index,
        selected_is_latest=job.selected_is_latest,
        parent_evaluated=True,
        parent_candidate_valid=True,
        parent_recovery=False,
        steering_after_parent_rad=0.11,
        speed_after_parent_mps=1.8,
        final_steering_rad=0.11,
        final_speed_mps=1.7,
    )
    node = AsyncShadowSnLptgMaplessRhNode.__new__(
        AsyncShadowSnLptgMaplessRhNode
    )
    node.sn_lptg_config = config
    node.sn_lptg_enabled = True
    node._sn_confirmation_gate = ConsecutiveSnLptgGate(
        required=2,
        maximum_candidate_delta_rad=config.neighbor_step_rad,
    )
    node._sn_exposure_gate = LeakyResidualYawExposureGate()
    node.sn_lptg_state_pub = _Publisher()
    clock = _Clock(1_040_000_000)
    node.get_clock = lambda: clock

    node._publish_shadow_result(job, result, context)

    values = node.sn_lptg_state_pub.messages[-1].data
    assert len(values) == STATE_FIELD_COUNT
    assert values[0] == STATE_SCHEMA_VERSION
    assert values[1] == 9.0
    assert values[29] == pytest.approx(result.worker_runtime_ms, rel=1.0e-5)
    assert values[33] == pytest.approx(40.0)
    assert values[34] == float(job.evidence_sequence)
    assert values[38] == 0.0
    assert values[42] == 0.0
    assert values[43] == 0.0
    assert values[44] == 0.0
    assert values[45] == 1.0
    assert values[48] == float(job.selected_gap_index)
    assert values[49] == float(result.informed_beam_count)
    assert all(math.isfinite(float(value)) for value in values)


def test_graceful_destroy_waits_for_worker_so_no_child_is_left_behind(
    monkeypatch,
):
    class _ExecutorForShutdown:
        def __init__(self):
            self.wait_values = []

        def shutdown(self, wait):
            self.wait_values.append(wait)

    class _Logger:
        def info(self, _message):
            pass

    node = AsyncShadowSnLptgMaplessRhNode.__new__(
        AsyncShadowSnLptgMaplessRhNode
    )
    executor = _ExecutorForShutdown()
    node._sn_worker = None
    node._sn_executor = executor
    node._sn_worker_ready_future = object()
    node.sn_lptg_published_count = 0
    node.sn_lptg_invalid_result_count = 0
    node.get_logger = lambda: _Logger()
    monkeypatch.setattr(
        ContinuousMaplessRhNode,
        "destroy_node",
        lambda _instance: "destroyed",
    )

    assert node.destroy_node() == "destroyed"
    assert executor.wait_values == [True]
    assert node._sn_executor is None
    assert node._sn_worker_ready_future is None
