"""Connect the page to the Python code: exact previews, one sampled batch, download."""

import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
from time import perf_counter
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from qiskit.providers.basic_provider import BasicSimulator

# Qollab only makes imported files readable, and the exporter hashes this one.
import phasecheck.fixtures  # noqa: F401

from measurement_lesson.exports import json_safe
from measurement_lesson.lesson import (
    DEMO_SEED,
    add_measured_results,
    exact_analysis,
    export_summary,
    run_record,
)
from measurement_lesson.runner import (
    check_mapping_probes,
    classify_route,
    lesson_counts,
    plan_circuits,
    submit_in_one_call,
)
from measurement_lesson.verdicts import build_contracts
from ui_snapshot import analyze_json, checked_plan

INTERFACE_VERSION = "3.0.2"
# Keep an explicit list for the preflight, in addition to the Python imports.
CONTRACT_SOURCE_PATHS = (
    "phasecheck/__init__.py",
    "phasecheck/backends.py",
    "phasecheck/circuits.py",
    "phasecheck/contract.py",
    "phasecheck/coverage.py",
    "phasecheck/execution.py",
    "phasecheck/explanations.py",
    "phasecheck/export.py",
    "phasecheck/fixtures.py",
    "phasecheck/selection.py",
    "phasecheck/states.py",
    "phasecheck/statistics.py",
)

_nonlocal_attempted = False
_latest_download = None


def check_contract_sources() -> None:
    """Name unreadable contract inputs before submitting a sampled job."""
    project_root = Path(__file__).resolve().parent
    for relative_path in CONTRACT_SOURCE_PATHS:
        try:
            (project_root / relative_path).read_bytes()
        except OSError as error:
            raise ValueError(
                f"Cannot prepare the contract: source file {relative_path} is "
                f"unreadable ({type(error).__name__}: {error}). "
                "No job was submitted."
            ) from error


def backend_json(backend) -> str:
    route = classify_route(backend, DEMO_SEED)
    return json.dumps(
        {
            "label": route["label"],
            "eligible": route["eligible"],
            "can_repeat": isinstance(backend, BasicSimulator),
            "seed": DEMO_SEED,
        },
        allow_nan=False,
    )


def run_json(backend, config_text: str) -> str:
    """Validate first; all probes and lesson circuits use one backend.run call."""
    global _nonlocal_attempted, _latest_download
    config, plan = checked_plan(config_text)
    local = isinstance(backend, BasicSimulator)
    if not local and _nonlocal_attempted:
        raise ValueError("This backend has used its one attempt. Stop and Run again.")
    _latest_download = None
    check_contract_sources()
    started = perf_counter()
    section = plan.sections[0]
    route = classify_route(backend, DEMO_SEED)
    planned = plan_circuits(plan)
    analysis = exact_analysis(section)
    # A failed or interrupted remote submission may still have created a job.
    # Reserve the attempt before the existing runner can submit anything.
    if not local:
        _nonlocal_attempted = True
    submission = submit_in_one_call(backend, planned, plan.shots, route["run_options"])
    mapping = None if submission["error"] else check_mapping_probes(planned, submission)
    measured = lesson_counts(planned, submission)
    with tempfile.TemporaryDirectory(prefix="phasecheck-ui-") as directory:
        analysis["contracts"] = build_contracts(
            section, plan.shots, DEMO_SEED, Path(directory)
        )
        add_measured_results(
            analysis, 0, route, submission, mapping, measured, plan.shots
        )
        exported = export_summary(analysis, plan)
        record = run_record(
            plan,
            route,
            planned,
            submission,
            mapping,
            [analysis],
            {"total": perf_counter() - started},
            exported,
        )
        identifier = uuid4().hex
        record["ui_run_id"] = identifier
        record["ui_version"] = INTERFACE_VERSION
        record["ui_config"] = config
        response = {
            "config": config,
            "run_id": identifier,
            "status": analysis["status"],
            "reason": analysis["no_verdict_reason"],
            "verdicts": analysis["verdicts"],
            "descriptive": analysis["descriptive"],
            "total_mismatches": analysis["total_mismatches"],
            "label": route["label"],
            "job_id": submission["job_id"],
            "mapping": mapping,
            "counts": [],
            "record": record,
        }
        # A mapping refusal must never draw apparently attributable observations.
        if mapping and mapping["passed"] and not submission["error"]:
            response["counts"] = [
                {
                    "role": role,
                    "basis": basis,
                    "counts": measured["counts"].get((0, role, i)),
                }
                for i, basis in enumerate(section.schedule)
                for role in ("reference", "candidate")
            ]
        response = json_safe(response)
        files = {
            "phasecheck-run.json": json.dumps(
                json_safe(record), indent=2, allow_nan=False
            ).encode()
        }
        if exported["error"] is None:
            contract_directory = analysis["contracts"]["extended"]["directory"]
            for path in sorted(contract_directory.iterdir()):
                if path.is_file():
                    files[path.name] = path.read_bytes()
        files["READ_ME.txt"] = (
            "PhaseCheck UI run. Read phasecheck-run.json for execution type, failures, "
            "mapping checks and the exact configuration. A contract is an expectation, "
            "not proof that a run passed. To repeat the check, run pytest on this folder "
            "with the app folder of the PhaseCheck repository on PYTHONPATH. "
            "Coverage is exact, ideal and limited to enumerated edits.\n"
        ).encode()
        stream = BytesIO()
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        _latest_download = (identifier, stream.getvalue())
    return json.dumps(response, allow_nan=False)


def download_json(run_id: str) -> str:
    if _latest_download is None or run_id != _latest_download[0]:
        raise ValueError("This download is no longer current. Run the check again.")
    return json.dumps(
        {
            "filename": f"phasecheck-{run_id[:12]}.zip",
            "base64": base64.b64encode(_latest_download[1]).decode("ascii"),
        }
    )


def offer_download(run_id: str) -> None:
    """Use the documented Qollab file-output bridge only after a user click."""
    from js import sendFile

    download = json.loads(download_json(run_id))
    sendFile(
        download["filename"], "application/zip", base64.b64decode(download["base64"])
    )
