"""Check that contracts still export when only imported or named files are readable."""

import ast
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

import ui_bridge
from mock_backends import RecordingBasicSimulator
from phasecheck.export import load_contract

APP = Path(__file__).resolve().parents[1] / "app"
CONFIG = {
    "example": "cluster4",
    "settings": "stabilizers",
    "edit": "auto",
    "shots": 1024,
}


def loaded_project_paths():
    return {
        Path(module.__file__).resolve()
        for module in list(sys.modules.values())
        if getattr(module, "__file__", None)
        and Path(module.__file__).resolve().is_relative_to(APP)
    }


def staged_project_paths():
    """Files that the loaded code imports or names in a string, as on Qollab."""
    imported = loaded_project_paths()
    staged = set(imported)
    for path in imported:
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                relative = Path(node.value)
                if len(node.value) < 200 and not relative.is_absolute():
                    candidate = APP / relative
                    if candidate.is_file():
                        staged.add(candidate.resolve())
    return staged


@pytest.fixture(autouse=True)
def reset_bridge(monkeypatch):
    monkeypatch.setattr(ui_bridge, "_nonlocal_attempted", False)
    monkeypatch.setattr(ui_bridge, "_latest_download", None)


@pytest.mark.parametrize("staging", ["named-paths", "imports-only"])
@pytest.mark.parametrize("settings", ["none", "stabilizers"])
def test_lazy_project_files_allow_verdict_and_valid_contract_download(
    monkeypatch, tmp_path, staging, settings
):
    staged = (
        staged_project_paths() if staging == "named-paths" else loaded_project_paths()
    )
    original_read = Path.read_bytes
    blocked = []

    def read_staged_file(path):
        if path.resolve().is_relative_to(APP) and path.resolve() not in staged:
            blocked.append(str(path.resolve().relative_to(APP)))
            raise OSError(29, "I/O error")
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", read_staged_file)
    backend = RecordingBasicSimulator()
    config = CONFIG | {"settings": settings}
    result = json.loads(ui_bridge.run_json(backend, json.dumps(config)))
    assert result["status"] == "verdicts", (result["reason"], blocked)
    assert len(backend.run_calls) == 1
    assert backend.run_calls[0]["num_circuits"] == (
        15 if settings == "stabilizers" else 11
    )
    assert not result["verdicts"]["fixed"]["candidate"]["detected"]
    assert result["verdicts"]["fixed"]["candidate"]["meaning"] == "blind spot"
    assert not result["verdicts"]["fixed"]["reference"]["detected"]
    if settings == "stabilizers":
        extended = result["verdicts"]["extended"]
        assert extended["candidate"]["detected"]
        assert any(row["basis"] == "ZXZX" for row in extended["candidate"]["failed"])
        assert not extended["reference"]["detected"]
    else:
        assert "extended" not in result["verdicts"]
    assert not blocked

    download = json.loads(ui_bridge.download_json(result["run_id"]))
    with ZipFile(BytesIO(base64.b64decode(download["base64"]))) as archive:
        assert {"contract.json", "reference.qpy", "test_phasecheck_contract.py"} <= set(
            archive.namelist()
        )
        for name in ("contract.json", "reference.qpy", "test_phasecheck_contract.py"):
            (tmp_path / name).write_bytes(archive.read(name))
        record = json.loads(archive.read("phasecheck-run.json"))
        assert record == result["record"]
    contract, reference = load_contract(tmp_path / "contract.json")
    assert reference.num_qubits == 4
    expected_schedule = ["ZZZZ", "XXXX", "YYYY", "XYXY"]
    if settings == "stabilizers":
        expected_schedule += ["XZXZ", "ZXZX"]
    expected_tests = 90 if settings == "stabilizers" else 60
    assert contract["schedule"] == expected_schedule
    assert contract["statistics"]["num_tests"] == expected_tests
    assert contract["statistics"]["per_test_alpha"] == 0.05 / expected_tests
    expected_hashes = {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in (APP / "phasecheck").glob("*.py")
    }
    assert contract["provenance"]["phasecheck_source_sha256"] == expected_hashes
    compile(
        (tmp_path / "test_phasecheck_contract.py").read_text(), "exported-test", "exec"
    )


def test_unreadable_contract_source_names_file_before_any_job(monkeypatch):
    original_read = Path.read_bytes

    def unreadable_source(path):
        if path.resolve() == APP / "phasecheck/fixtures.py":
            raise OSError(29, "I/O error")
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", unreadable_source)
    backend = RecordingBasicSimulator()
    with pytest.raises(ValueError, match="phasecheck/fixtures.py"):
        ui_bridge.run_json(backend, json.dumps(CONFIG))
    assert backend.run_calls == []
    assert ui_bridge._latest_download is None


def test_source_preflight_with_only_imported_files_in_a_fresh_process():
    # A clean interpreter prevents another test from importing fixtures for us.
    script = r"""
from pathlib import Path
import sys

app = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(app))
import ui_bridge

loaded = {
    Path(module.__file__).resolve()
    for module in list(sys.modules.values())
    if getattr(module, "__file__", None)
}
original_read = Path.read_bytes

def read_imported_source(path):
    if path.resolve().is_relative_to(app) and path.resolve() not in loaded:
        raise OSError(29, "I/O error")
    return original_read(path)

Path.read_bytes = read_imported_source
ui_bridge.check_contract_sources()
print("All contract sources readable through imported files; no job submitted.")
"""
    result = subprocess.run(
        [sys.executable, "-B", "-I", "-c", script, str(APP)],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "All contract sources readable" in result.stdout
