"""The page data agrees with the core; invalid and stale results are refused."""

import base64
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

import ui_bridge
from ui_snapshot import analyze_json
from mock_backends import (
    PermutedResultsSimulator,
    RecordingBasicSimulator,
    RoundedCountsBackend,
    ShortCountsSimulator,
)

ROOT = Path(__file__).resolve().parents[1]


def configuration(**changes):
    return {
        "example": "cluster4",
        "settings": "none",
        "edit": "auto",
        "shots": 1024,
    } | changes


@pytest.fixture(autouse=True)
def reset_attempts(monkeypatch):
    monkeypatch.setattr(ui_bridge, "_nonlocal_attempted", False)
    monkeypatch.setattr(ui_bridge, "_latest_download", None)


def test_exact_cluster_visibility_changes_only_when_setting_added():
    fixed = json.loads(analyze_json(json.dumps(configuration())))
    extended = json.loads(
        analyze_json(json.dumps(configuration(settings="stabilizers")))
    )
    assert fixed["coverage"]["num_edits"] == 17
    assert fixed["coverage"]["fixed"]["count"] == 10
    assert fixed["coverage"]["extended"]["count"] == 10
    assert not fixed["selected_edit"]["visibility"]["visible_to_extended"]
    assert extended["coverage"]["extended"]["count"] == 0
    assert extended["selected_edit"]["visibility"]["visible_to_extended"]
    assert extended["budget"] == {
        "circuits": 15,
        "shots_per_circuit": 1024,
        "total_shots": 15360,
        "mapping_probes": 3,
    }


def test_bell_trap_and_deleted_gate_diagram_use_actual_circuit():
    bell = json.loads(analyze_json(json.dumps(configuration(example="bell"))))
    distributions = {d["basis"]: d for d in bell["distributions"]}
    assert distributions["ZZ"]["reference"] == distributions["ZZ"]["candidate"]
    assert distributions["XX"]["reference"] != distributions["XX"]["candidate"]
    candidate = bell["circuits"]["candidate"]
    assert candidate["gates"][2]["name"] == "z"
    assert candidate["gates"][2]["changed"]
    deletion = json.loads(
        analyze_json(json.dumps(configuration(example="bell", edit="delete@1")))
    )
    assert len(deletion["circuits"]["candidate"]["gates"]) == 1
    assert deletion["circuits"]["candidate"]["edit"]["qubits"] == [0, 1]


@pytest.mark.parametrize(
    "changes",
    [
        {"shots": 0},
        {"shots": True},
        {"shots": 1.5},
        {"shots": 100001},
        {"example": "tour"},
        {"settings": "ZZZZ"},
        {"settings": "XZZ"},
        {"edit": "not-an-edit"},
        {"extra": "forbidden"},
    ],
)
def test_invalid_controls_submit_nothing(changes):
    backend = RecordingBasicSimulator()
    with pytest.raises((ValueError, TypeError)):
        ui_bridge.run_json(backend, json.dumps(configuration(**changes)))
    assert backend.run_calls == []


def test_one_batch_verdicts_and_matching_export():
    backend = RecordingBasicSimulator()
    config = configuration(settings="stabilizers")
    result = json.loads(ui_bridge.run_json(backend, json.dumps(config)))
    assert len(backend.run_calls) == 1
    assert backend.run_calls[0]["num_circuits"] == 15
    assert result["config"] == config
    assert result["status"] == "verdicts"
    assert result["verdicts"]["fixed"]["candidate"]["meaning"] == "blind spot"
    assert result["verdicts"]["extended"]["candidate"]["detected"]
    assert result["mapping"]["passed"]
    assert len(result["counts"]) == 12
    download = json.loads(ui_bridge.download_json(result["run_id"]))
    with ZipFile(BytesIO(base64.b64decode(download["base64"]))) as archive:
        record = json.loads(archive.read("phasecheck-run.json"))
        contract = json.loads(archive.read("contract.json"))
        assert record == result["record"]
        assert record["ui_run_id"] == result["run_id"]
        assert contract["schedule"] == ["ZZZZ", "XXXX", "YYYY", "XYXY", "XZXZ", "ZXZX"]
        assert "test_phasecheck_contract.py" in archive.namelist()
        assert "reference.qpy" in archive.namelist()
    with pytest.raises(ValueError, match="no longer current"):
        ui_bridge.download_json("some-other-run")


def test_mapping_refusal_draws_no_observations_and_no_verdict():
    result = json.loads(
        ui_bridge.run_json(PermutedResultsSimulator(), json.dumps(configuration()))
    )
    assert result["status"] == "no counts"
    assert result["verdicts"] is None
    assert result["counts"] == []
    assert not result["mapping"]["passed"]


def test_short_counts_keep_actual_totals_and_refuse_verdict():
    result = json.loads(
        ui_bridge.run_json(ShortCountsSimulator(), json.dumps(configuration()))
    )
    assert result["status"] == "descriptive"
    assert result["verdicts"] is None
    assert len(result["total_mismatches"]) == 8
    assert all(sum(row["counts"].values()) == 1023 for row in result["counts"])


def test_unknown_backend_is_descriptive_and_cannot_submit_twice():
    backend = RoundedCountsBackend()
    info = json.loads(ui_bridge.backend_json(backend))
    assert not info["eligible"] and not info["can_repeat"]
    result = json.loads(ui_bridge.run_json(backend, json.dumps(configuration())))
    assert result["status"] == "descriptive"
    assert result["verdicts"] is None
    with pytest.raises(ValueError, match="one attempt"):
        ui_bridge.run_json(backend, json.dumps(configuration()))
    assert len(backend.run_calls) == 1


def test_interrupt_reserves_nonlocal_attempt_and_clears_old_download(monkeypatch):
    backend = RoundedCountsBackend()
    monkeypatch.setattr(ui_bridge, "_latest_download", ("old", b"old"))

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(ui_bridge, "submit_in_one_call", interrupt)
    with pytest.raises(KeyboardInterrupt):
        ui_bridge.run_json(backend, json.dumps(configuration()))
    assert ui_bridge._nonlocal_attempted
    assert ui_bridge._latest_download is None


def test_project_limits_and_entrypoint_shape():
    files = [
        path
        for path in (ROOT / "app").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]
    assert len(files) <= 100
    assert all(path.stat().st_size < 2_000_000 for path in files)
    assert "<script" not in (ROOT / "app/index.html").read_text()
    assert "callPromising(backend" in (ROOT / "app/main.js").read_text()
    assert "new " not in (ROOT / "app/main.js").read_text()
