from dataclasses import FrozenInstanceError
import fcntl
import json
import os
from pathlib import Path
import signal

import pytest

from vda_rhp_benchmark.campaign_runner import (
    CampaignRow,
    CampaignRunner,
    run_campaign_with_signal_handlers,
)
from vda_rhp_benchmark.case_runner import (
    CaseResult,
    CleanupIncomplete,
    RunnerTermination,
)
from vda_rhp_benchmark.manifest import CaseManifest


def base_manifest():
    return CaseManifest.from_dict(
        {
            "case_id": "base",
            "run_id": "campaign",
            "method": "zero_command",
            "track": "base_track",
            "seed": 0,
            "ros_domain_id": 140,
            "vehicle_ros_domain_id": 10,
            "ros_localhost_only": True,
            "duration_s": 1.0,
            "bridge_drive_topic": "/drive_sim",
            "planner_drive_topic": "/drive_vda_shadow",
            "auto_reset_on_collision": False,
            "relay_enabled": False,
            "topics": [
                "/scan",
                "/odom",
                "/drive_vda_shadow",
                "/f1tenth_gym/experiment_status",
            ],
            "processes": [
                {
                    "name": "controller",
                    "role": "controller",
                    "argv": [
                        "ros2",
                        "run",
                        "vda_rhp_benchmark",
                        "vda_rhp_zero_command",
                    ],
                    "startup_timeout_s": 1.0,
                    "shutdown_timeout_s": 1.0,
                    "required": True,
                }
            ],
        }
    )


def variant_resolver(manifest, track, method):
    assert method == "zero_command"
    processes = [process.to_dict() for process in manifest.processes]
    environment = dict(processes[0].get("environment", {}))
    environment["TRACK_VARIANT"] = track
    processes[0]["environment"] = environment
    return {
        "map_base": "/tracks/{}/map".format(track),
        "map_yaml": "/tracks/{}/map.yaml".format(track),
        "map_image": "/tracks/{}/map.png".format(track),
        "centerline_csv": "/tracks/{}/centerline.csv".format(track),
        "processes": processes,
    }


class FakeRunner:
    def __init__(self, result=None, error=None, case_directory=None):
        self.result = result
        self.error = error
        self.case_directory = case_directory
        self.calls = 0

    def run(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


class FakeCampaignSignalApi:
    SIGTERM = signal.SIGTERM
    SIGHUP = signal.SIGHUP
    SIGINT = signal.SIGINT

    def __init__(self):
        self.original = {
            self.SIGTERM: object(),
            self.SIGHUP: object(),
            self.SIGINT: object(),
        }
        self.handlers = dict(self.original)

    def signal(self, signum, handler):
        previous = self.handlers[signum]
        self.handlers[signum] = handler
        return previous


def test_registered_matrix_expands_to_real_immutable_configurations_and_delegates_each(
    tmp_path,
):
    delegated = []

    def factory(manifest):
        delegated.append(manifest)
        return FakeRunner(
            CaseResult(
                status="completed",
                reason="duration_reached",
                result_path=Path("/tmp") / manifest.case_id,
            )
        )

    campaign = CampaignRunner(
        base_manifest(), factory, tmp_path / "state", variant_resolver
    )
    registered = campaign.register_matrix(
        tracks=("spielberg", "levine"), methods=("zero_command",), seeds=(1, 2)
    )
    assert len(registered) == 4
    assert len({(item.track, item.method, item.seed) for item in registered}) == 4
    assert {item.extra["map_base"] for item in registered} == {
        "/tracks/spielberg/map",
        "/tracks/levine/map",
    }
    assert len({item.processes[0].argv for item in registered}) == 1
    assert all(
        process.environment["VDA_RHP_CASE_SEED"] == str(item.seed)
        for item in registered
        for process in item.processes
    )
    with pytest.raises(FrozenInstanceError):
        registered[0].seed = 99

    rows = campaign.run_all()
    assert len(rows) == 4
    assert delegated == list(registered)
    assert all(row.status == "completed" for row in rows)


def test_campaign_retains_launch_collision_and_dnf_failure_rows(tmp_path):
    outcomes = {
        1: RuntimeError("spawn refused"),
        2: CaseResult(
            "collision",
            "collision_observed",
            Path("/tmp/collision"),
            evidence_failure="partial bag evidence rejected",
        ),
        3: CaseResult(
            "dnf", "required_process_exited", Path("/tmp/dnf")
        ),
    }

    def factory(manifest):
        outcome = outcomes[manifest.seed]
        if isinstance(outcome, Exception):
            return FakeRunner(error=outcome)
        return FakeRunner(result=outcome)

    campaign = CampaignRunner(
        base_manifest(), factory, tmp_path / "state", variant_resolver
    )
    campaign.register_matrix(
        tracks=("spielberg",), methods=("zero_command",), seeds=(1, 2, 3)
    )
    rows = campaign.run_all()
    assert [(row.seed, row.status) for row in rows] == [
        (1, "launch_failure"),
        (2, "collision"),
        (3, "dnf"),
    ]
    assert "spawn refused" in rows[0].reason
    assert rows[1].reason == "collision_observed"
    assert rows[1].evidence_failure == "partial bag evidence rejected"


def test_campaign_classifies_typed_finalization_error_as_evidence_dnf(tmp_path):
    from vda_rhp_benchmark.offline_evaluator import EvidenceFinalizationError

    error = EvidenceFinalizationError("bag closure could not be proven")
    campaign = CampaignRunner(
        base_manifest(),
        lambda manifest: FakeRunner(
            error=error,
            case_directory=Path("/tmp") / manifest.case_id,
        ),
        tmp_path / "state",
        variant_resolver,
    )
    campaign.register_matrix(("spielberg",), ("zero_command",), (1,))

    rows = campaign.run_all()

    assert len(rows) == 1
    assert rows[0].status == "dnf"
    assert rows[0].reason == (
        "evidence_failure: bag closure could not be proven"
    )
    assert rows[0].evidence_failure == "bag closure could not be proven"
    assert rows[0].result_path == Path("/tmp/spielberg_zero_command_seed_001")


def test_campaign_rows_and_registrations_are_append_only(tmp_path):
    campaign = CampaignRunner(
        base_manifest(),
        lambda manifest: FakeRunner(
            CaseResult("completed", "duration_reached", Path("/tmp/result"))
        ),
        tmp_path / "state",
        variant_resolver,
    )
    campaign.register_matrix(("spielberg",), ("zero_command",), (1,))
    with pytest.raises(ValueError, match="already registered"):
        campaign.register_matrix(("spielberg",), ("zero_command",), (1,))
    rows = campaign.run_all()
    with pytest.raises(FrozenInstanceError):
        rows[0].status = "replaced"
    with pytest.raises(RuntimeError, match="replace"):
        campaign.run_all()
    with pytest.raises(RuntimeError, match="delete"):
        campaign.delete_row("spielberg", "zero_command", 1)
    assert campaign.rows == rows


def test_campaign_rejects_label_only_track_or_method_changes(tmp_path):
    def label_only(manifest, track, method):
        processes = [process.to_dict() for process in manifest.processes]
        processes[0]["environment"] = {"PROCESS_TAG": method}
        processes[0]["argv"].extend(["-p", "publish_rate_hz:=37"])
        return {
            "map_base": "/tracks/{}/map".format(track),
            "map_yaml": "/tracks/{}/map.yaml".format(track),
            "map_image": "/tracks/{}/map.png".format(track),
            "centerline_csv": "/tracks/{}/centerline.csv".format(track),
            "processes": processes,
        }

    campaign = CampaignRunner(
        base_manifest(),
        lambda manifest: FakeRunner(),
        tmp_path / "state",
        label_only,
    )
    with pytest.raises(ValueError, match="controller executable identity"):
        campaign.register_matrix(("spielberg",), ("reactive",), (1,))


def test_campaign_track_variant_must_replace_the_full_asset_tuple(tmp_path):
    def partial_track(manifest, track, method):
        return {
            "map_base": "/tracks/{}/map".format(track),
            "centerline_csv": "/tracks/{}/centerline.csv".format(track),
            "processes": [process.to_dict() for process in manifest.processes],
        }

    campaign = CampaignRunner(
        base_manifest(),
        lambda manifest: FakeRunner(),
        tmp_path / "state",
        partial_track,
    )
    with pytest.raises(ValueError, match="full map asset tuple"):
        campaign.register_matrix(("spielberg",), ("zero_command",), (1,))


def test_campaign_rejects_track_asset_path_aliases_of_the_base(tmp_path):
    base = base_manifest().to_dict()
    track_root = tmp_path / "tracks/spielberg"
    assets = {
        "map_base": str(track_root / "map"),
        "map_yaml": str(track_root / "map.yaml"),
        "map_image": str(track_root / "map.png"),
        "centerline_csv": str(track_root / "centerline.csv"),
    }
    base.update(assets)
    manifest = CaseManifest.from_dict(base)

    def path_aliases(manifest, track, method):
        del track, method
        resolved = {
            name: str(Path(value).parent / "alias" / ".." / Path(value).name)
            for name, value in assets.items()
        }
        resolved["processes"] = [
            process.to_dict() for process in manifest.processes
        ]
        return resolved

    campaign = CampaignRunner(
        manifest,
        lambda resolved: FakeRunner(),
        tmp_path / "state",
        path_aliases,
    )

    with pytest.raises(ValueError, match="canonical.*asset tuple"):
        campaign.register_matrix(("same_track_alias",), ("zero_command",), (1,))


def test_campaign_persists_registry_before_launch_and_resumes_exact_rows(tmp_path):
    state = tmp_path / "state"
    launches = []

    def factory(manifest):
        assert (state / "campaign_registry.json").is_file()
        launches.append(manifest.case_id)
        return FakeRunner(
            CaseResult("completed", "duration_reached", Path("/tmp") / manifest.case_id)
        )

    campaign = CampaignRunner(base_manifest(), factory, state, variant_resolver)
    registered = campaign.register_matrix(
        ("spielberg",), ("zero_command",), (1, 2)
    )
    first_rows = campaign.run_all()
    registry = json.loads((state / "campaign_registry.json").read_text())
    assert len(registry["registry_sha256"]) == 64
    assert registry["manifests"] == [item.to_dict() for item in registered]
    persisted_rows = (state / "campaign_results.jsonl").read_text().splitlines()
    assert len(persisted_rows) == 2

    def forbidden_factory(manifest):
        raise AssertionError("a persisted campaign row must not be relaunched")

    resumed = CampaignRunner(
        base_manifest(), forbidden_factory, state, variant_resolver
    )
    resumed.register_matrix(("spielberg",), ("zero_command",), (1, 2))
    assert resumed.run_all() == first_rows
    assert launches == [item.case_id for item in registered]


def test_campaign_lock_is_held_for_the_whole_run_and_blocks_a_second_launcher(
    tmp_path,
):
    state = tmp_path / "state"
    launches = []

    def factory(manifest):
        launches.append(manifest.seed)
        contender = os.open(
            str(state / "campaign.lock"), os.O_RDWR | os.O_CREAT, 0o644
        )
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(contender)
        return FakeRunner(
            CaseResult("completed", "duration_reached", tmp_path / "completed")
        )

    campaign = CampaignRunner(base_manifest(), factory, state, variant_resolver)
    campaign.register_matrix(("spielberg",), ("zero_command",), (1,))
    rows = campaign.run_all()
    assert [row.status for row in rows] == ["completed"]
    assert launches == [1]

    occupied = os.open(
        str(state / "campaign.lock"), os.O_RDWR | os.O_CREAT, 0o644
    )
    fcntl.flock(occupied, fcntl.LOCK_EX | fcntl.LOCK_NB)
    blocked_launches = []
    blocked = CampaignRunner(
        base_manifest(),
        lambda manifest: blocked_launches.append(manifest.seed),
        state,
        variant_resolver,
    )
    blocked.register_matrix(("spielberg",), ("zero_command",), (1,))
    try:
        with pytest.raises(RuntimeError, match="campaign is already running"):
            blocked.run_all()
    finally:
        fcntl.flock(occupied, fcntl.LOCK_UN)
        os.close(occupied)
    assert blocked_launches == []


def test_campaign_preserves_failure_path_and_continues_after_invalid_result(tmp_path):
    case_path = tmp_path / "case-result"

    def factory(manifest):
        if manifest.seed == 1:
            return FakeRunner(error=RuntimeError("boom"), case_directory=case_path)
        if manifest.seed == 2:
            return FakeRunner(result={"not": "a CaseResult"})
        return FakeRunner(
            CaseResult("completed", "duration_reached", tmp_path / "completed")
        )

    campaign = CampaignRunner(
        base_manifest(), factory, tmp_path / "state", variant_resolver
    )
    campaign.register_matrix(("spielberg",), ("zero_command",), (1, 2, 3))
    rows = campaign.run_all()
    assert [(row.seed, row.status) for row in rows] == [
        (1, "launch_failure"),
        (2, "launch_failure"),
        (3, "completed"),
    ]
    assert rows[0].result_path == case_path
    assert "TypeError" in rows[1].reason


def test_campaign_refuses_registry_replacement_or_hash_tampering(tmp_path):
    state = tmp_path / "state"
    factory = lambda manifest: FakeRunner(  # noqa: E731
        CaseResult("completed", "duration_reached", tmp_path / manifest.case_id)
    )
    first = CampaignRunner(base_manifest(), factory, state, variant_resolver)
    first.register_matrix(("spielberg",), ("zero_command",), (1,))
    first.run_all()

    replacement = CampaignRunner(
        base_manifest(), factory, state, variant_resolver
    )
    replacement.register_matrix(("spielberg",), ("zero_command",), (2,))
    with pytest.raises(RuntimeError, match="registry differs"):
        replacement.run_all()

    registry_path = state / "campaign_registry.json"
    registry = json.loads(registry_path.read_text())
    registry["manifests"][0]["case_id"] = "tampered"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    tampered = CampaignRunner(base_manifest(), factory, state, variant_resolver)
    tampered.register_matrix(("spielberg",), ("zero_command",), (1,))
    with pytest.raises(RuntimeError, match="hash mismatch"):
        tampered.run_all()


@pytest.mark.parametrize("frame_kind", ["truncated", "empty", "unterminated"])
def test_campaign_partial_result_frame_fails_closed_before_any_launch(
    tmp_path, frame_kind
):
    state = tmp_path / "state"
    launches = []
    campaign = CampaignRunner(
        base_manifest(),
        lambda manifest: launches.append(manifest.seed),
        state,
        variant_resolver,
    )
    registered = campaign.register_matrix(
        ("spielberg",), ("zero_command",), (1,)
    )
    campaign._persist_or_validate_registry()
    if frame_kind == "truncated":
        payload = b'{"track":"spielberg"'
    elif frame_kind == "empty":
        payload = b""
    else:
        payload = campaign._canonical_bytes(
            CampaignRow(
                track=registered[0].track,
                method=registered[0].method,
                seed=registered[0].seed,
                case_id=registered[0].case_id,
                status="completed",
                reason="duration_reached",
                result_path=None,
            ).to_dict()
        )
    (state / "campaign_results.jsonl").write_bytes(payload)

    with pytest.raises(RuntimeError, match="campaign result row is invalid"):
        campaign.run_all()
    assert launches == []


def test_cleanup_failure_row_is_fsynced_before_abort_and_blocks_resume(
    tmp_path, monkeypatch
):
    state = tmp_path / "state"
    case_path = tmp_path / "contaminated-case"
    launches = []
    real_fsync = os.fsync
    fsynced_names = []

    def recording_fsync(fd):
        try:
            fsynced_names.append(Path(os.readlink("/proc/self/fd/{}".format(fd))).name)
        except OSError:
            fsynced_names.append("unknown")
        return real_fsync(fd)

    monkeypatch.setattr(
        "vda_rhp_benchmark.campaign_runner.os.fsync", recording_fsync
    )

    def factory(manifest):
        launches.append(manifest.seed)
        if manifest.seed != 1:
            raise AssertionError("contaminated campaign launched a later row")
        return FakeRunner(
            error=CleanupIncomplete((3101,)), case_directory=case_path
        )

    campaign = CampaignRunner(base_manifest(), factory, state, variant_resolver)
    campaign.register_matrix(("spielberg",), ("zero_command",), (1, 2))
    with pytest.raises(CleanupIncomplete):
        campaign.run_all()

    persisted = [
        json.loads(line)
        for line in (state / "campaign_results.jsonl").read_text().splitlines()
    ]
    assert [(row["seed"], row["status"]) for row in persisted] == [
        (1, "cleanup_failure")
    ]
    assert persisted[0]["result_path"] == str(case_path)
    assert fsynced_names[-2:] == ["campaign_results.jsonl", "state"]
    assert launches == [1]

    resumed_launches = []

    def forbidden_factory(manifest):
        resumed_launches.append(manifest.seed)
        raise AssertionError("cleanup barrier must fail before any spawn")

    resumed = CampaignRunner(
        base_manifest(), forbidden_factory, state, variant_resolver
    )
    resumed.register_matrix(("spielberg",), ("zero_command",), (1, 2))
    with pytest.raises(RuntimeError, match="cleanup_failure.*barrier"):
        resumed.run_all()
    assert resumed_launches == []


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_runner_termination_is_durable_and_resume_skips_the_interrupted_row(
    tmp_path, signum
):
    state = tmp_path / "state"
    case_path = tmp_path / "interrupted-case"
    campaign = CampaignRunner(
        base_manifest(),
        lambda manifest: FakeRunner(
            error=RunnerTermination(signum), case_directory=case_path
        ),
        state,
        variant_resolver,
    )
    campaign.register_matrix(("spielberg",), ("zero_command",), (1,))

    with pytest.raises(RunnerTermination):
        campaign.run_all()

    persisted = [
        json.loads(line)
        for line in (state / "campaign_results.jsonl").read_text().splitlines()
    ]
    assert [(row["status"], row["result_path"]) for row in persisted] == [
        ("interrupted", str(case_path))
    ]
    assert "signal {}".format(signum) in persisted[0]["reason"]

    resumed_launches = []

    def forbidden_factory(manifest):
        resumed_launches.append(manifest.seed)
        raise AssertionError("persisted interrupted row must not be relaunched")

    resumed = CampaignRunner(
        base_manifest(), forbidden_factory, state, variant_resolver
    )
    resumed.register_matrix(("spielberg",), ("zero_command",), (1,))
    rows = resumed.run_all()
    assert [(row.status, row.result_path) for row in rows] == [
        ("interrupted", case_path)
    ]
    assert resumed_launches == []


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_campaign_signal_immediately_before_row_append_is_deferred_until_durable(
    tmp_path, monkeypatch, signum
):
    state = tmp_path / "state"
    fake_signals = FakeCampaignSignalApi()
    campaign = CampaignRunner(
        base_manifest(),
        lambda manifest: FakeRunner(
            CaseResult("completed", "duration_reached", tmp_path / "completed")
        ),
        state,
        variant_resolver,
    )
    campaign.register_matrix(("spielberg",), ("zero_command",), (1,))
    real_append = campaign._append_row

    def signal_then_append(row):
        fake_signals.handlers[signum](signum, None)
        real_append(row)

    monkeypatch.setattr(campaign, "_append_row", signal_then_append)
    with pytest.raises(RunnerTermination) as raised:
        run_campaign_with_signal_handlers(campaign, signal_api=fake_signals)
    assert raised.value.signum == signum
    assert fake_signals.handlers == fake_signals.original
    persisted = [
        json.loads(line)
        for line in (state / "campaign_results.jsonl").read_text().splitlines()
    ]
    assert [(row["seed"], row["status"]) for row in persisted] == [
        (1, "completed")
    ]

    resumed_launches = []
    resumed = CampaignRunner(
        base_manifest(),
        lambda manifest: resumed_launches.append(manifest.seed),
        state,
        variant_resolver,
    )
    resumed.register_matrix(("spielberg",), ("zero_command",), (1,))
    assert [row.status for row in resumed.run_all()] == ["completed"]
    assert resumed_launches == []


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_campaign_signal_during_partial_row_write_completes_and_fsyncs_the_frame(
    tmp_path, monkeypatch, signum
):
    state = tmp_path / "state"
    fake_signals = FakeCampaignSignalApi()
    campaign = CampaignRunner(
        base_manifest(),
        lambda manifest: FakeRunner(
            CaseResult("completed", "duration_reached", tmp_path / "completed")
        ),
        state,
        variant_resolver,
    )
    campaign.register_matrix(("spielberg",), ("zero_command",), (1,))
    real_write = os.write
    real_fsync = os.fsync
    injected = {"value": False}
    results_fsynced = {"value": False}

    def partial_write_then_signal(descriptor, payload):
        path = Path(os.readlink("/proc/self/fd/{}".format(descriptor)))
        if path.name != "campaign_results.jsonl" or injected["value"]:
            return real_write(descriptor, payload)
        injected["value"] = True
        written = real_write(descriptor, payload[: max(1, len(payload) // 2)])
        fake_signals.handlers[signum](signum, None)
        return written

    def record_fsync(descriptor):
        path = Path(os.readlink("/proc/self/fd/{}".format(descriptor)))
        if path.name == "campaign_results.jsonl":
            results_fsynced["value"] = True
        return real_fsync(descriptor)

    monkeypatch.setattr(
        "vda_rhp_benchmark.campaign_runner.os.write", partial_write_then_signal
    )
    monkeypatch.setattr(
        "vda_rhp_benchmark.campaign_runner.os.fsync", record_fsync
    )
    with pytest.raises(RunnerTermination) as raised:
        run_campaign_with_signal_handlers(campaign, signal_api=fake_signals)
    assert raised.value.signum == signum
    assert injected["value"] is True
    assert results_fsynced["value"] is True
    persisted = [
        json.loads(line)
        for line in (state / "campaign_results.jsonl").read_text().splitlines()
    ]
    assert [(row["seed"], row["status"]) for row in persisted] == [
        (1, "completed")
    ]


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_campaign_signal_after_row_fsync_is_rethrown_only_after_commit(
    tmp_path, monkeypatch, signum
):
    state = tmp_path / "state"
    fake_signals = FakeCampaignSignalApi()
    campaign = CampaignRunner(
        base_manifest(),
        lambda manifest: FakeRunner(
            CaseResult("completed", "duration_reached", tmp_path / "completed")
        ),
        state,
        variant_resolver,
    )
    campaign.register_matrix(("spielberg",), ("zero_command",), (1,))
    real_fsync = os.fsync
    injected = {"value": False}

    def fsync_then_signal(descriptor):
        result = real_fsync(descriptor)
        path = Path(os.readlink("/proc/self/fd/{}".format(descriptor)))
        if path.name == "campaign_results.jsonl" and not injected["value"]:
            injected["value"] = True
            fake_signals.handlers[signum](signum, None)
        return result

    monkeypatch.setattr(
        "vda_rhp_benchmark.campaign_runner.os.fsync", fsync_then_signal
    )
    with pytest.raises(RunnerTermination) as raised:
        run_campaign_with_signal_handlers(campaign, signal_api=fake_signals)
    assert raised.value.signum == signum
    assert injected["value"] is True
    persisted = [
        json.loads(line)
        for line in (state / "campaign_results.jsonl").read_text().splitlines()
    ]
    assert [(row["seed"], row["status"]) for row in persisted] == [
        (1, "completed")
    ]
