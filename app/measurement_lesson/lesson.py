"""Run the measurement-visibility lesson for one press of Qollab's Run button.

Stages, each timed: check the Run settings; compute exact distributions and
visibility; build every circuit; submit them in one backend.run call; check the
mapping probes, then build the contracts and apply them, or describe the counts on
routes without established sampling; print the lesson with its figures; offer the
contract and a run record for download.
"""

import base64
from datetime import datetime, timezone
from hashlib import sha256
from numbers import Real
from pathlib import Path
import tempfile
from time import perf_counter

from phasecheck.backends import circuit_sha256, contract_sha256, environment_record
from phasecheck.circuits import bell_state
from phasecheck.coverage import EQUIVALENCE_TOLERANCE
from phasecheck.execution import ideal_state
from phasecheck.states import pure_state_trace_distance

from measurement_lesson import console, figures
from measurement_lesson.exact import setting_distributions, visibility_matrix
from measurement_lesson.exports import offer_files, read_written_contract
from measurement_lesson.run_settings import (
    LessonPlan,
    LessonSection,
    RunSettingsError,
    plan_lesson,
)
from measurement_lesson.runner import (
    check_mapping_probes,
    classify_route,
    lesson_counts,
    plan_circuits,
    submit_in_one_call,
)
from measurement_lesson.verdicts import (
    ALPHA,
    build_contracts,
    descriptive_parities,
    section_verdicts,
)

# Fixed on 2026-10-07 before the first run; never re-picked after seeing results.
DEMO_SEED = 20261007
RECORD_FORMAT = "phasecheck-qollab-lesson-run"
EXACT_LABEL = "exact ideal computation from statevectors; no backend"


def run_lesson(backend, *, example, settings, edit, shots) -> dict | None:
    """Print the lesson for these Run settings and return its run record."""
    print(console.TITLE)
    try:
        plan = plan_lesson(example, settings, edit, shots)
    except RunSettingsError as error:
        _print_lines(console.invalid_settings_lines(str(error).splitlines()))
        return None
    route = classify_route(backend, DEMO_SEED)
    _print_lines(console.header_lines(plan, route))
    timings = {}

    started = perf_counter()
    analyses = [exact_analysis(section) for section in plan.sections]
    timings["coverage"] = perf_counter() - started

    started = perf_counter()
    planned = plan_circuits(plan)
    timings["circuit building"] = perf_counter() - started

    print()
    print(console.submission_line(planned, plan.shots), flush=True)
    started = perf_counter()
    submission = submit_in_one_call(backend, planned, plan.shots, route["run_options"])
    timings["run"] = perf_counter() - started

    started = perf_counter()
    mapping = None if submission["error"] else check_mapping_probes(planned, submission)
    measured = lesson_counts(planned, submission)
    # A fresh temporary directory; on Qollab it lives in memory for this run only.
    workspace = Path(tempfile.mkdtemp(prefix="phasecheck-lesson-"))
    for section_index, analysis in enumerate(analyses):
        analysis["contracts"] = build_contracts(
            analysis["section"], plan.shots, DEMO_SEED, workspace
        )
        add_measured_results(
            analysis, section_index, route, submission, mapping, measured, plan.shots
        )
    timings["analysis"] = perf_counter() - started

    _print_lines(console.run_status_lines(submission, mapping))
    figure_number, figure_seconds = 0, 0.0
    for number, analysis in enumerate(analyses, start=1):
        print()
        _print_lines(console.section_title_lines(number, analysis))
        figure_number, seconds = print_exact_results(analysis, figure_number)
        figure_seconds += seconds
        _print_lines(measured_lines(analysis, route))
    timings["figures"] = figure_seconds

    started = perf_counter()
    export = export_summary(analyses[-1], plan)
    record = run_record(
        plan, route, planned, submission, mapping, analyses, timings, export
    )
    export["offers"] = offer_files(export["files"], record)
    timings["export"] = perf_counter() - started
    print()
    _print_lines(console.export_lines(len(analyses) + 1, export))
    print()
    _print_lines(console.limits_lines(len(analyses) + 2))
    print()
    print(console.timing_line(timings))
    return record


def exact_analysis(section: LessonSection) -> dict:
    """Visibility and distributions for one section, before anything is run."""
    matrix = visibility_matrix(
        section.reference,
        list(section.fixed_settings),
        list(section.extra_settings),
    )
    analysis = {
        "section": section,
        "matrix": matrix,
        "candidate_row": next(
            row for row in matrix["rows"] if row["mutant_id"] == section.edit_id
        ),
    }
    if section.example.name == "bell":
        z_basis = "Z" * section.example.num_qubits
        (reference_z,) = setting_distributions(section.reference, [z_basis])
        (candidate_z,) = setting_distributions(section.candidate, [z_basis])
        analysis["z_probabilities"] = (
            reference_z["probabilities"],
            candidate_z["probabilities"],
        )
        analysis["z_identical"] = (
            max(
                abs(probability - candidate_z["probabilities"][outcome])
                for outcome, probability in reference_z["probabilities"].items()
            )
            <= 1e-12
        )
        analysis["candidate_is_phi_minus"] = (
            pure_state_trace_distance(
                ideal_state(section.candidate),
                ideal_state(bell_state(phase_flip=True)),
            )
            <= EQUIVALENCE_TOLERANCE
        )
    else:
        analysis["distributions"] = setting_distributions(
            section.reference, section.schedule
        )
    return analysis


def add_measured_results(
    analysis: dict,
    section_index: int,
    route: dict,
    submission: dict,
    mapping: dict | None,
    measured: dict,
    shots: int,
) -> None:
    """Verdicts on eligible routes; otherwise measured parities, or the reason none."""
    section = analysis["section"]
    analysis.update(
        status="no counts",
        verdicts=None,
        descriptive=None,
        total_mismatches=[],
        no_verdict_reason=None,
    )
    if submission["error"]:
        analysis["no_verdict_reason"] = "the run failed"
        return
    if not mapping["passed"]:
        analysis["no_verdict_reason"] = "the mapping check failed"
        return
    keys = [
        (section_index, role, setting_index)
        for role in ("reference", "candidate")
        for setting_index in range(len(section.schedule))
    ]
    problems = [
        measured["problems"][key] for key in keys if key in measured["problems"]
    ]
    if problems:
        analysis["no_verdict_reason"] = f"unusable counts: {'; '.join(problems)}"
        return
    counts = {
        role: [
            measured["counts"][(section_index, role, setting_index)]
            for setting_index in range(len(section.schedule))
        ]
        for role in ("reference", "candidate")
    }
    analysis["total_mismatches"] = [
        {
            "circuit": f"{section.example.name}-{role}-{basis}",
            "total": sum(setting_counts.values()),
            "requested": shots,
        }
        for role in ("reference", "candidate")
        for basis, setting_counts in zip(section.schedule, counts[role])
        if sum(setting_counts.values()) != shots
    ]
    contracts = analysis["contracts"]
    if route["eligible"] and contracts["error"] is None:
        verdicts = section_verdicts(
            section, contracts, counts, analysis["candidate_row"]
        )
        refusals = [
            verdict["no_verdict_reason"]
            for verdict_pair in verdicts.values()
            for verdict in verdict_pair.values()
            if verdict["detected"] is None
        ]
        if not refusals:
            analysis.update(status="verdicts", verdicts=verdicts)
            return
        reason = f"the contract's test refused these counts ({refusals[0]})"
    elif route["eligible"]:
        reason = f"the contract could not be built ({contracts['error']})"
    else:
        reason = "this route's counts are not established as independent samples"
    analysis.update(
        status="descriptive",
        descriptive=descriptive_parities(section, counts),
        no_verdict_reason=reason,
    )


def print_exact_results(analysis: dict, figure_number: int) -> tuple[int, float]:
    """Text versions first, each followed by its figure; returns figure time."""
    section = analysis["section"]
    seconds = 0.0
    figure_number += 1
    if section.example.name == "bell":
        _print_lines(console.bell_z_lines(analysis, figure_number))
        candidate = (
            "Φ− candidate" if analysis["candidate_is_phi_minus"] else "candidate"
        )
        comparison = "Identical" if analysis["z_identical"] else "Different"
        seconds += draw(
            figures.bell_z_figure,
            figure_number,
            f"{comparison} Z-basis distributions: Φ+ reference and {candidate} "
            "(exact)",
            *analysis["z_probabilities"],
        )
    else:
        _print_lines(console.distribution_lines(analysis, figure_number))
        seconds += draw(
            figures.distribution_figure,
            figure_number,
            f"{section.example.title} reference: exact outcome probabilities",
            analysis["distributions"],
            len(section.fixed_settings),
            section.example.num_qubits,
        )
    if not section.is_tour_opener:
        figure_number += 1
        _print_lines(console.matrix_lines(analysis, figure_number))
        seconds += draw(
            figures.visibility_figure,
            figure_number,
            visibility_title(analysis),
            analysis["matrix"],
            section.edit_id,
        )
    return figure_number, seconds


def visibility_title(analysis: dict) -> str:
    section = analysis["section"]
    matrix = analysis["matrix"]
    num_edits = matrix["num_edits"] - matrix["num_input_equivalent"]
    summary = f"fixed four: {matrix['fixed']['count']} of {num_edits} blind"
    if section.extra_settings:
        summary += (
            f" · with {', '.join(section.extra_settings)}: "
            f"{matrix['extended']['count']} of {num_edits} blind"
        )
    return (
        "Which single-gate edits can each setting see?\n"
        f"{section.example.title}, exact · {summary}"
    )


def draw(build_figure, *arguments) -> float:
    """Build and show one figure; on failure say so and keep the text version."""
    started = perf_counter()
    try:
        figures.show(build_figure(*arguments))
    except Exception as error:
        figures.close_all()
        print(
            f"  Figure not drawn ({type(error).__name__}: {error}); "
            "its text version is above."
        )
    return perf_counter() - started


def measured_lines(analysis: dict, route: dict) -> list[str]:
    if analysis["status"] == "verdicts":
        return console.verdict_lines(analysis, route)
    if analysis["status"] == "descriptive":
        return console.descriptive_lines(analysis, route)
    return console.no_counts_lines(analysis, route)


def export_summary(analysis: dict, plan: LessonPlan) -> dict:
    """The contract this run offers: the last section's extended contract."""
    section = analysis["section"]
    kind = "extended" if section.extra_settings else "fixed-four"
    summary = (
        f"{kind} contract for {section.example.name}: {len(section.schedule)} "
        f"settings × {console.shot_count(plan.shots)}, α = {ALPHA}, seed {DEMO_SEED}"
    )
    contracts = analysis["contracts"]
    if contracts["error"]:
        return {
            "summary": summary,
            "error": contracts["error"],
            "files": None,
            "contract_sha256": None,
            "reference_qpy": None,
        }
    entry = contracts["extended"]
    contract_text, reference_bytes = read_written_contract(entry["directory"])
    return {
        "summary": summary,
        "error": None,
        "files": (contract_text, reference_bytes),
        "contract_sha256": contract_sha256(entry["contract"]),
        "reference_qpy": {
            "sha256": sha256(reference_bytes).hexdigest(),
            "base64": base64.b64encode(reference_bytes).decode("ascii"),
        },
    }


def run_record(
    plan: LessonPlan,
    route: dict,
    planned: list,
    submission: dict,
    mapping: dict | None,
    analyses: list[dict],
    timings: dict,
    export: dict,
) -> dict:
    """Everything needed to audit this run later; nothing else survives it."""
    submission_fields = (
        "backend_run_calls",
        "num_circuits",
        "shots",
        "run_options",
        "transpilation",
        "job_id",
        "result_type",
        "error",
        "count_errors",
    )
    return {
        "format": RECORD_FORMAT,
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "lesson": console.TITLE,
        "run_settings": {
            "example": plan.example,
            "settings": plan.settings,
            "edit": plan.edit,
            "shots": plan.shots,
        },
        "demo_seed": DEMO_SEED,
        "execution_label": route["label"],
        "verdicts_allowed": route["eligible"],
        "backend": route["backend"],
        "counts_semantics": route["counts_semantics"],
        "environment": _environment(),
        "submission": {field: submission[field] for field in submission_fields},
        "circuits": [_circuit_record(item, submission) for item in planned],
        "mapping_check": mapping,
        "sections": [_section_record(analysis, route) for analysis in analyses],
        "export": {
            "summary": export["summary"],
            "error": export["error"],
            "contract_sha256": export["contract_sha256"],
            "reference_qpy": export["reference_qpy"],
        },
        "timings_seconds": dict(timings),
        "limits": list(console.LIMITS),
    }


def _circuit_record(item, submission: dict) -> dict:
    raw_counts = submission["raw_counts"][item.index]
    numeric = bool(raw_counts) and all(
        isinstance(count, Real) for count in raw_counts.values()
    )
    return {
        "index": item.index,
        "name": item.name,
        "role": item.role,
        "basis": item.basis,
        "num_qubits": item.num_qubits,
        "section_index": item.section_index,
        "setting_index": item.setting_index,
        "expected_outcome": item.expected_outcome,
        "qpy_sha256": circuit_sha256(item.circuit),
        "returned_name": submission["returned_names"][item.index],
        "raw_counts": raw_counts,
        "total": sum(raw_counts.values()) if numeric else None,
    }


def _section_record(analysis: dict, route: dict) -> dict:
    section = analysis["section"]
    matrix = analysis["matrix"]
    exact = {
        "label": EXACT_LABEL,
        "visibility": {
            "settings": matrix["settings"],
            "num_fixed": matrix["num_fixed"],
            "rows": [
                {
                    field: row[field]
                    for field in (
                        "mutant_id",
                        "input_equivalent",
                        "visible_by_setting",
                        "trace_distance",
                    )
                }
                for row in matrix["rows"]
            ],
            "fixed": matrix["fixed"],
            "extended": matrix["extended"],
            "coverage_counts": matrix["coverage_counts"],
        },
    }
    if "distributions" in analysis:
        exact["distributions"] = [
            {
                field: summary[field]
                for field in ("basis", "support", "max_probability", "flat")
            }
            for summary in analysis["distributions"]
        ]
    else:
        exact["z_probabilities"] = dict(
            zip(("reference", "candidate"), analysis["z_probabilities"])
        )
        exact["z_identical"] = analysis["z_identical"]
    contracts = analysis["contracts"]
    return {
        "example": section.example.name,
        "title": section.example.title,
        "is_tour_opener": section.is_tour_opener,
        "edit": {"id": section.edit_id, "description": section.edit_description},
        "fixed_settings": list(section.fixed_settings),
        "extra_settings": list(section.extra_settings),
        "settings_source": section.settings_source,
        "reference_qpy_sha256": circuit_sha256(section.reference),
        "candidate_qpy_sha256": circuit_sha256(section.candidate),
        "exact": exact,
        "measured": {
            "label": route["label"],
            "status": analysis["status"],
            "no_verdict_reason": analysis["no_verdict_reason"],
            "verdicts": analysis["verdicts"],
            "descriptive": analysis["descriptive"],
            "total_mismatches": analysis["total_mismatches"],
        },
        "contracts": {
            "error": contracts["error"],
            **{
                f"{key}_sha256": contract_sha256(contracts[key]["contract"])
                for key in ("fixed", "extended")
                if key in contracts
            },
        },
    }


def _environment() -> dict:
    try:
        return environment_record()
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _print_lines(lines: list[str]) -> None:
    for line in lines:
        print(line)
