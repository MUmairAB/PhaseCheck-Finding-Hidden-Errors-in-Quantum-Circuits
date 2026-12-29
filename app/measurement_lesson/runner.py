"""One backend.run call per Run: mapping probes plus every lesson circuit.

IonQ backends accept one job per Run, so every backend receives a single list holding
every circuit, and results are mapped back by list index. Three mapping probes with
certain, distinct and asymmetric outcomes sit first, in the middle and last. If any
probe's most frequent outcome is wrong, no counts are used. The probes catch reversed
bit order, and a reordering that moves a probe, such as a shift, a reversal or a sort,
unless the moved probe happens to receive a matching outcome. They cannot see two
lesson circuits trading places with each other.
"""

from dataclasses import dataclass

from qiskit import QuantumCircuit, transpile
from qiskit.providers.basic_provider import BasicSimulator

from phasecheck.backends import (
    backend_counts_semantics,
    describe_backend,
    normalized_counts,
)
from phasecheck.execution import measurement_circuit

from measurement_lesson.run_settings import LessonPlan

TRANSPILE_OPTIONS = {"optimization_level": 0, "seed_transpiler": 0}


@dataclass
class PlannedCircuit:
    role: str  # "probe", "reference" or "candidate"
    name: str
    basis: str
    num_qubits: int
    circuit: QuantumCircuit
    section_index: int | None = None
    setting_index: int | None = None
    expected_outcome: str | None = None
    index: int = -1


def classify_route(backend, seed: int) -> dict:
    """Seed only BasicSimulator, and allow verdicts only on established routes."""
    is_basic_simulator = isinstance(backend, BasicSimulator)
    run_options = {"seed_simulator": seed} if is_basic_simulator else {}
    try:
        semantics = backend_counts_semantics(backend, run_options)
    except Exception as error:
        semantics = {
            "eligible_for_parity_tests": False,
            "conversion": "unknown",
            "sampling": "not established",
            "basis": f"classification failed: {type(error).__name__}: {error}",
        }
    eligible = semantics["eligible_for_parity_tests"]
    if eligible and is_basic_simulator:
        label = (
            "sampled ideal simulation · Qiskit BasicSimulator · "
            f"seed_simulator {seed}"
        )
    elif eligible:
        label = f"sampled ideal simulation · {semantics['basis']}"
    else:
        label = "noise-model or unverified backend · measured values only, no verdict"
    return {
        "backend": describe_backend(backend),
        "run_options": run_options,
        "counts_semantics": semantics,
        "eligible": eligible,
        "label": label,
        "tag": "[sampled ideal]" if eligible else "[measured, no verdict]",
    }


def mapping_probes(width: int) -> list[PlannedCircuit]:
    """Three probes with certain outcomes; outcome strings put q0 on the right."""
    last = width - 1
    one_on_q0 = QuantumCircuit(width)
    one_on_q0.x(0)
    minus_on_q1 = QuantumCircuit(width)
    minus_on_q1.x(1)
    minus_on_q1.h(1)
    # S-dagger H|0> is the -1 eigenstate of Y, so measuring Y on it reads 1.
    minus_i_on_last = QuantumCircuit(width)
    minus_i_on_last.x(0)
    minus_i_on_last.h(last)
    minus_i_on_last.sdg(last)
    specifications = [
        ("one-on-q0", one_on_q0, "Z" * width, "0" * last + "1"),
        (
            "minus-on-q1",
            minus_on_q1,
            "ZX" + "Z" * (width - 2),
            "0" * (width - 2) + "10",
        ),
        (
            f"one-on-q0-minus-i-on-q{last}",
            minus_i_on_last,
            "Z" * last + "Y",
            "1" + "0" * (width - 2) + "1",
        ),
    ]
    probes = []
    for label, prepared, basis, expected_outcome in specifications:
        # Same rotations and measure_all as every lesson circuit.
        measured = measurement_circuit(prepared, basis)
        measured.name = f"probe-{label}"
        probes.append(
            PlannedCircuit(
                role="probe",
                name=measured.name,
                basis=basis,
                num_qubits=width,
                circuit=measured,
                expected_outcome=expected_outcome,
            )
        )
    return probes


def plan_circuits(plan: LessonPlan) -> list[PlannedCircuit]:
    """Every circuit of the Run in submission order: one per setting and role."""
    lesson_circuits = []
    for section_index, section in enumerate(plan.sections):
        for setting_index, basis in enumerate(section.schedule):
            for role, prepared in (
                ("reference", section.reference),
                ("candidate", section.candidate),
            ):
                measured = measurement_circuit(prepared, basis)
                measured.name = f"{section.example.name}-{role}-{basis}"
                lesson_circuits.append(
                    PlannedCircuit(
                        role=role,
                        name=measured.name,
                        basis=basis,
                        num_qubits=prepared.num_qubits,
                        circuit=measured,
                        section_index=section_index,
                        setting_index=setting_index,
                    )
                )
    first_probe, middle_probe, last_probe = mapping_probes(plan.max_qubits)
    half = len(lesson_circuits) // 2
    ordered = [
        first_probe,
        *lesson_circuits[:half],
        middle_probe,
        *lesson_circuits[half:],
        last_probe,
    ]
    for index, planned in enumerate(ordered):
        planned.index = index
    return ordered


def submit_in_one_call(
    backend, planned: list[PlannedCircuit], shots: int, run_options: dict
) -> dict:
    """Transpile, call backend.run exactly once, and keep each circuit's raw counts."""
    submission = {
        "backend_run_calls": 0,
        "num_circuits": len(planned),
        "shots": shots,
        "run_options": run_options,
        "transpilation": TRANSPILE_OPTIONS,
        "job_id": None,
        "result_type": None,
        "error": None,
        "raw_counts": [None] * len(planned),
        "returned_names": [None] * len(planned),
        "count_errors": {},
    }
    try:
        transpiled = transpile(
            [item.circuit for item in planned], backend=backend, **TRANSPILE_OPTIONS
        )
    except Exception as error:
        submission["error"] = (
            "transpilation for this backend failed before submission: "
            f"{type(error).__name__}: {error}"
        )
        return submission
    submission["backend_run_calls"] = 1
    try:
        job = backend.run(transpiled, shots=shots, **run_options)
    except Exception as error:
        submission["error"] = f"backend.run failed: {type(error).__name__}: {error}"
        return submission
    submission["job_id"] = _job_id(job)
    try:
        result = job.result()
    except Exception as error:
        submission["error"] = (
            f"the job's result could not be read: {type(error).__name__}: {error}"
        )
        return submission
    submission["result_type"] = f"{type(result).__module__}.{type(result).__name__}"
    num_results = len(result.results)
    if num_results != len(planned):
        submission["error"] = (
            f"the backend returned {num_results} results for "
            f"{len(planned)} submitted circuits"
        )
        return submission
    for index in range(len(planned)):
        submission["returned_names"][index] = _experiment_name(result.results[index])
        try:
            submission["raw_counts"][index] = dict(result.get_counts(index))
        except Exception as error:
            submission["count_errors"][index] = f"{type(error).__name__}: {error}"
    return submission


def check_mapping_probes(planned: list[PlannedCircuit], submission: dict) -> dict:
    """Each probe's most frequent outcome must be its known outcome, uniquely."""
    rows = []
    for item in planned:
        if item.role != "probe":
            continue
        row = {
            "name": item.name,
            "position": item.index,
            "basis": item.basis,
            "expected": item.expected_outcome,
        }
        try:
            counts = usable_counts(
                submission["raw_counts"][item.index], item.num_qubits
            )
        except (TypeError, ValueError) as error:
            reason = f"its counts were unusable ({str(error).rstrip('.')})"
            rows.append(row | {"passed": False, "reason": reason})
            continue
        total = sum(counts.values())
        top_count = max(counts.values())
        most_frequent = sorted(
            outcome for outcome, count in counts.items() if count == top_count
        )
        passed = most_frequent == [item.expected_outcome]
        if passed:
            reason = None
        elif len(most_frequent) == 1:
            reason = f"its most frequent outcome was {most_frequent[0]}"
        else:
            reason = f"no single most frequent outcome ({', '.join(most_frequent)})"
        rows.append(
            row
            | {
                "most_frequent": most_frequent,
                "total": total,
                "expected_fraction": counts.get(item.expected_outcome, 0) / total,
                "passed": passed,
                "reason": reason,
            }
        )
    return {"passed": all(row["passed"] for row in rows), "probes": rows}


def lesson_counts(planned: list[PlannedCircuit], submission: dict) -> dict:
    """Normalized counts by (section, role, setting), or why each cannot be used."""
    counts, problems = {}, {}
    for item in planned:
        if item.role == "probe":
            continue
        key = (item.section_index, item.role, item.setting_index)
        try:
            counts[key] = usable_counts(
                submission["raw_counts"][item.index], item.num_qubits
            )
        except (TypeError, ValueError) as error:
            problems[key] = f"{item.name}: {str(error).rstrip('.')}"
    return {"counts": counts, "problems": problems}


def usable_counts(raw_counts, num_qubits: int) -> dict[str, int]:
    """Integer counts over n-bit outcomes that hold at least one shot."""
    counts = normalized_counts(raw_counts or {}, num_qubits)
    # normalized_counts accepts zero entries, but zero shots support no fraction.
    if sum(counts.values()) == 0:
        raise ValueError("The backend returned no shots.")
    return counts


def _job_id(job) -> str | None:
    try:
        return str(job.job_id())
    except Exception:
        return None


def _experiment_name(experiment) -> str | None:
    header = getattr(experiment, "header", None)
    if isinstance(header, dict):
        return header.get("name")
    return getattr(header, "name", None)
