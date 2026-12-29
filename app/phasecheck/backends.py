"""Run PhaseCheck measurement settings on a Qiskit backend and keep the raw results.

The adapter accepts any Qiskit backend whose run() returns a job with job_id(),
status() and result(). Each setting is measured with the same basis rotations as the
local sampler, transpiled for the backend and submitted as its own job. Every job ID
is written to the run record before the next submission and before any waiting.
Counts are normalized at one boundary, Result.get_counts, and must be integer counts
over n-bit outcome strings; nothing is clipped, renormalized or replaced.

The tests use Qiskit's BasicSimulator, a local sampled ideal simulator. IonQ backends
were not tested.
"""

from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import io
import json
from math import isfinite
from numbers import Real
from pathlib import Path
import platform
import time

import numpy as np
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.providers import JobStatus
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.providers.jobstatus import JOB_FINAL_STATES

from phasecheck.execution import measurement_circuit
from phasecheck.explanations import explain_comparison
from phasecheck.export import check_counts_against_contract, setting_seed

RECORD_FORMAT = "phasecheck-backend-run"
RECORD_FORMAT_VERSION = 1
LOCAL_EXECUTION_MODE = "sampled ideal local simulation (Qiskit BasicSimulator)"
# Status and result retrieval are idempotent, so they may be retried. Submission is
# never retried: a repeated call could create a duplicate job.
RETRIEVAL_ATTEMPTS = 3
RETRIEVAL_PAUSE_SECONDS = 2.0
DEFAULT_TIMEOUT_SECONDS = 900.0
DEFAULT_POLL_SECONDS = 2.0
RECORDED_PACKAGES = ("qiskit", "qiskit-ionq", "numpy", "scipy")
# Width of per-job seeds passed through seed_option. qiskit-ionq 1.1.1 seeds its
# client-side sampler with numpy RandomState, which accepts only 32-bit seeds.
SEED_BITS_CHOICES = (32, 64)
# What a caller may declare about count semantics for a route this module cannot verify.
COUNTS_DECLARATIONS = ("sampled_counts", "rounded_probabilities", "unknown")
RESUBMISSION_NOTE = (
    "A submission call that did not finish may still have created a job; check the "
    "provider's job list before submitting again."
)

# Each probe prepares a state whose ideal outcome in its basis is certain, so a wrong
# qubit-to-bit mapping or basis rotation changes the most frequent outcome.
MAPPING_PROBES = [
    {"label": "one-on-q0", "operations": [("x", 0)], "basis": "ZZ", "expected": "01"},
    {"label": "one-on-q1", "operations": [("x", 1)], "basis": "ZZ", "expected": "10"},
    {
        "label": "minus-on-q1",
        "operations": [("x", 1), ("h", 1)],
        "basis": "ZX",
        "expected": "10",
    },
    {
        "label": "minus-i-on-q0",
        "operations": [("h", 0), ("sdg", 0)],
        "basis": "YZ",
        "expected": "01",
    },
    {
        "label": "one-on-q2",
        "operations": [("x", 2)],
        "basis": "ZZZ",
        "expected": "100",
    },
]
# Two identical uniform-superposition jobs: independent samples almost never agree.
DUPLICATE_PROBE = {"operations": [("h", 0), ("h", 1)], "basis": "ZZ"}
PROBE_SHOTS = 256


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def environment_record() -> dict:
    """Python, platform and package versions; a missing package is recorded as None."""
    packages = {}
    for package in RECORDED_PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def describe_backend(backend) -> dict:
    backend_type = type(backend)
    version = getattr(backend, "backend_version", None)
    return {
        "name": str(backend.name),
        "class": f"{backend_type.__module__}.{backend_type.__qualname__}",
        "backend_version": None if version is None else str(version),
    }


def circuit_sha256(circuit: QuantumCircuit) -> str:
    """Hash of the circuit's QPY serialization, used as its identity in records."""
    buffer = io.BytesIO()
    qpy.dump(circuit, buffer)
    return sha256(buffer.getvalue()).hexdigest()


def contract_sha256(contract: dict) -> str:
    payload = json.dumps(
        contract, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(payload.encode()).hexdigest()


def backend_counts_semantics(
    backend, run_options: dict, declared: str | None = None
) -> dict:
    """Classify how a backend produces integer counts, and whether tests may use them.

    The record keeps two questions apart: how the client converts results into counts,
    and whether the counts are established as independent samples. Integer counts that
    sum to the requested shots establish neither. Known routes come from source
    inspection of one provider version; any other route stays unverified. A caller's
    declaration for an unknown route is recorded as provenance, not verification.
    """
    if declared is not None and declared not in COUNTS_DECLARATIONS:
        raise ValueError(
            f"counts_semantics must be one of {list(COUNTS_DECLARATIONS)}."
        )
    semantics = {
        "eligible_for_parity_tests": False,
        "conversion": "unknown",
        "sampling": "not established",
        "basis": "provider behavior has not been verified",
    }
    is_ionq = any(
        cls.__module__.startswith("qiskit_ionq.") for cls in type(backend).__mro__
    )
    if is_ionq:
        try:
            version = metadata.version("qiskit-ionq")
        except metadata.PackageNotFoundError:
            version = None
        semantics["provider_version"] = version
        is_simulator = backend.name == "ionq_simulator"
        backend_noise_model = getattr(backend.options, "noise_model", None)
        if is_simulator:
            semantics["backend_noise_model"] = backend_noise_model
            semantics["requested_noise_model"] = run_options.get(
                "noise_model", backend_noise_model
            )
        if version == "1.1.1":
            # IonQJob._format_result samples only if the backend options say ideal.
            client_samples = is_simulator and backend_noise_model == "ideal"
            semantics["basis"] = (
                "qiskit-ionq 1.1.1 IonQJob._format_result and _build_counts, "
                "checked offline with real provider objects"
            )
            if client_samples:
                semantics["conversion"] = (
                    "the client draws shots from the returned probabilities "
                    "(numpy RandomState)"
                )
            else:
                semantics["conversion"] = (
                    "the client rounds returned probabilities times shots"
                )
            if client_samples and semantics["requested_noise_model"] == "ideal":
                semantics.update(
                    eligible_for_parity_tests=True,
                    sampling="established: client draws from the ideal simulator's "
                    "exact probabilities",
                )
            elif client_samples:
                semantics["sampling"] = (
                    "not established: the client samples noise-model probabilities "
                    "whose origin (exact values or measured frequencies) is "
                    "not documented"
                )
            else:
                semantics["sampling"] = (
                    "not established: rounding is a conversion and does not show "
                    "whether the probabilities were exact values or measured "
                    "frequencies"
                )
    elif isinstance(backend, BasicSimulator):
        semantics.update(
            eligible_for_parity_tests=True,
            conversion="the local simulator samples each shot",
            sampling="established: Qiskit BasicSimulator samples shots locally",
            basis="Qiskit BasicSimulator",
        )
    if declared is not None and declared != "unknown":
        if semantics["conversion"] != "unknown":
            if (declared == "sampled_counts") != semantics["eligible_for_parity_tests"]:
                raise ValueError(
                    "The declared count semantics conflict with the known "
                    "provider route."
                )
        else:
            semantics.update(
                declared=declared,
                eligible_for_parity_tests=declared == "sampled_counts",
                sampling="declared by the caller; not verified here",
                basis="caller declaration; verify against the installed provider",
            )
    return semantics


def _json_safe(value):
    """Convert provider result data to JSON types without silently dropping fields."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, float) and not isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    # Unknown provider objects are kept as text and marked with their type.
    return {"unserialized_type": type(value).__qualname__, "repr": repr(value)}


def _write_record(record_path: Path, record: dict) -> None:
    # Replace atomically so an interruption never leaves a half-written record.
    record["updated_utc"] = _now()
    temporary_path = record_path.with_name(record_path.name + ".tmp")
    temporary_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary_path.replace(record_path)


def _start_record(
    record_path, *, purpose: str, backend, execution_mode: str, details: dict
) -> tuple[Path, dict]:
    record_path = Path(record_path)
    if record_path.exists():
        raise FileExistsError(
            f"{record_path} exists; run records are never overwritten."
        )
    if not isinstance(execution_mode, str) or not execution_mode.strip():
        raise ValueError(
            "State the execution mode, e.g. 'IonQ cloud simulator (ideal) via Qollab'."
        )
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "format": RECORD_FORMAT,
        "format_version": RECORD_FORMAT_VERSION,
        "purpose": purpose,
        "status": "submitting",
        "created_utc": _now(),
        "execution_mode": execution_mode,
        "backend": describe_backend(backend),
        "environment": environment_record(),
        **details,
        "jobs": [],
    }
    _write_record(record_path, record)
    return record_path, record


def _record_failure(record: dict, record_path: Path, error: BaseException) -> None:
    # A failed submission keeps its status, even when the provider raised TimeoutError,
    # so the record keeps pointing to reconciliation rather than to collection.
    if isinstance(error, KeyboardInterrupt):
        record["status"] = "interrupted"
    elif record["status"] == "submission_failed":
        pass
    elif isinstance(error, TimeoutError):
        record["status"] = "timed_out"
    else:
        record["status"] = "failed"
    record["error"] = {"type": type(error).__name__, "message": str(error)}
    _write_record(record_path, record)


def job_seed(seed: int, index: int, seed_bits: int = 64) -> int:
    """Independent per-job seed; with 64 bits it equals the contract's setting seed."""
    if seed_bits == 64:
        return setting_seed(seed, index)
    if seed_bits == 32:
        return int(
            np.random.SeedSequence([int(seed), int(index)]).generate_state(
                1, dtype=np.uint32
            )[0]
        )
    raise ValueError("seed_bits must be 32 or 64.")


def _validated_run_options(run_options, seed_option, seed_bits=64) -> dict:
    if isinstance(seed_bits, bool) or seed_bits not in SEED_BITS_CHOICES:
        raise ValueError("seed_bits must be 32 or 64.")
    run_options = dict(run_options or {})
    if "shots" in run_options:
        raise ValueError(
            "Shots come from the contract or probe; omit them from run_options."
        )
    if seed_option is not None and (
        not isinstance(seed_option, str)
        or not seed_option
        or seed_option in run_options
    ):
        raise ValueError(
            "seed_option must name one backend run option not already set."
        )
    try:
        json.dumps(run_options, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "run_options must be JSON-serializable for the record."
        ) from error
    return run_options


def _plan_jobs(
    circuits: list[QuantumCircuit],
    bases: list[str],
    labels: list[str],
    backend,
    *,
    shots: int,
    seed: int,
    run_options: dict,
    seed_option: str | None,
    seed_bits: int,
    optimization_level: int,
    seed_transpiler: int,
) -> list[dict]:
    """Transpile once for the backend and fix every job's exact run options."""
    transpiled_circuits = transpile(
        circuits,
        backend=backend,
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
    )
    plans = []
    for index, (circuit, basis, label) in enumerate(
        zip(transpiled_circuits, bases, labels)
    ):
        job_options = dict(run_options)
        if seed_option is not None:
            job_options[seed_option] = job_seed(seed, index, seed_bits)
        plans.append(
            {
                "circuit": circuit,
                "entry": {
                    "index": index,
                    "label": label,
                    "basis": basis,
                    "requested_shots": shots,
                    "run_options": job_options,
                    "transpiled": {
                        "qpy_sha256": circuit_sha256(circuit),
                        "depth": circuit.depth(),
                        "operation_counts": dict(circuit.count_ops()),
                    },
                    "job_id": None,
                    "status": "planned",
                    "retrieval_errors": [],
                },
            }
        )
    return plans


def _submit_jobs(plans: list[dict], backend, record: dict, record_path: Path) -> list:
    """Submit each circuit once, saving its job ID before the next submission."""
    record["jobs"] = [plan["entry"] for plan in plans]
    jobs = []
    for plan in plans:
        entry = plan["entry"]
        try:
            job = backend.run(
                plan["circuit"], shots=entry["requested_shots"], **entry["run_options"]
            )
            entry["job_id"] = str(job.job_id())
        except BaseException as error:
            # The unfinished call may have created a remote job: record it, re-raise.
            interrupted = isinstance(error, KeyboardInterrupt)
            entry["status"] = (
                "submission_interrupted" if interrupted else "submission_failed"
            )
            record["status"] = "interrupted" if interrupted else "submission_failed"
            record["resubmission_note"] = RESUBMISSION_NOTE
            raise
        entry["status"] = "submitted"
        entry["submitted_utc"] = _now()
        _write_record(record_path, record)
        jobs.append(job)
    record["status"] = "submitted"
    _write_record(record_path, record)
    return jobs


def _retrieve(operation, description: str, error_log: list):
    """Call an idempotent retrieval with bounded retries; never used for submission."""
    for attempt in range(1, RETRIEVAL_ATTEMPTS + 1):
        try:
            return operation()
        except Exception as error:
            error_log.append(f"{type(error).__name__}: {error}")
            if attempt == RETRIEVAL_ATTEMPTS:
                raise RuntimeError(
                    f"{description} failed after {RETRIEVAL_ATTEMPTS} attempts."
                ) from error
            time.sleep(RETRIEVAL_PAUSE_SECONDS)


def normalized_counts(raw_counts, num_qubits: int) -> dict[str, int]:
    """Integer counts keyed by n-bit q0-right strings; anything else is refused."""
    counts = {}
    for outcome, count in dict(raw_counts).items():
        if (
            not isinstance(outcome, str)
            or len(outcome) != num_qubits
            or any(bit not in "01" for bit in outcome)
        ):
            raise ValueError(
                f"Backend outcome {outcome!r} is not a {num_qubits}-bit string."
            )
        if (
            isinstance(count, bool)
            or not isinstance(count, Real)
            or not isfinite(count)
            or count < 0
            or int(count) != count
        ):
            raise ValueError(
                f"Backend count {count!r} for outcome {outcome} is not a nonnegative "
                "integer; the backend may have returned probabilities, not counts."
            )
        counts[outcome] = int(count)
    if not counts:
        raise ValueError("The backend returned no counts.")
    return counts


def _wait_for_job(job, entry: dict, *, timeout_seconds: float, poll_seconds: float):
    deadline = time.monotonic() + timeout_seconds
    while True:
        status = _retrieve(
            job.status, f"Status of job {entry['job_id']}", entry["retrieval_errors"]
        )
        if status in JOB_FINAL_STATES:
            return status
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Job {entry['job_id']} was still {status.name} after "
                f"{timeout_seconds} s; its ID is in the record, so collect it later "
                "instead of resubmitting."
            )
        time.sleep(poll_seconds)


def _collect_jobs(
    jobs: list,
    record: dict,
    record_path: Path,
    *,
    num_qubits_by_job: list[int],
    require_requested_shots: bool,
    timeout_seconds: float,
    poll_seconds: float,
) -> None:
    """Wait for each job, keep its raw result, then normalize its counts."""
    for job, entry, num_qubits in zip(jobs, record["jobs"], num_qubits_by_job):
        # A resumed run keeps the counts it already collected.
        if entry["status"] == "collected":
            continue
        status = _wait_for_job(
            job, entry, timeout_seconds=timeout_seconds, poll_seconds=poll_seconds
        )
        entry["final_status"] = status.name
        if status != JobStatus.DONE:
            entry["status"] = "job_failed"
            raise RuntimeError(
                f"Job {entry['job_id']} ended as {status.name}; it was not resubmitted."
            )
        result = _retrieve(
            job.result, f"Result of job {entry['job_id']}", entry["retrieval_errors"]
        )
        # Keep the provider's own representation before any normalization.
        entry["raw_result"] = _json_safe(result.to_dict())
        _write_record(record_path, record)
        if len(result.results) != 1:
            raise ValueError("Each job must return exactly one experiment.")
        entry["counts"] = normalized_counts(result.get_counts(0), num_qubits)
        entry["actual_shots"] = sum(entry["counts"].values())
        entry["status"] = "collected"
        entry["collected_utc"] = _now()
        _write_record(record_path, record)

    # Check totals only after every job is collected, so all raw results are kept.
    short_jobs = [
        f"{entry['job_id']} ({entry['actual_shots']} of {entry['requested_shots']})"
        for entry in record["jobs"]
        if entry["actual_shots"] != entry["requested_shots"]
    ]
    if require_requested_shots and short_jobs:
        raise ValueError(
            "These jobs do not match the contract's shot budget: "
            f"{', '.join(short_jobs)}. Counts rounded from exact probabilities, as "
            "qiskit-ionq returns for noise-model simulators, are not samples."
        )


def setting_circuits(contract: dict, circuit: QuantumCircuit) -> list[QuantumCircuit]:
    """Measure the circuit under test once per scheduled setting, keeping repeats."""
    if circuit.num_qubits != contract["num_qubits"]:
        raise ValueError("The circuit under test has a different qubit count.")
    circuits = []
    for index, basis in enumerate(contract["schedule"]):
        # Same rotations as the local sampler; measure_all puts qubit i in bit i.
        measured = measurement_circuit(circuit, basis)
        measured.name = f"setting-{index}-{basis}"
        circuits.append(measured)
    return circuits


def _finish_contract_check(contract: dict, record: dict, record_path: Path) -> dict:
    settings = [
        {
            "basis": entry["basis"],
            "job_id": entry["job_id"],
            "requested_shots": entry["requested_shots"],
            "actual_shots": entry["actual_shots"],
            "counts": entry["counts"],
        }
        for entry in record["jobs"]
    ]
    result = check_counts_against_contract(contract, settings)
    explanations = explain_comparison(result["comparison"])
    record.update(
        status="completed",
        detected=result["detected"],
        verdict=result["verdict"],
        comparison=result["comparison"],
        explanations=explanations,
        finished_utc=_now(),
    )
    _write_record(record_path, record)
    return result | {
        "execution_mode": record["execution_mode"],
        "backend": record["backend"],
        "explanations": explanations,
        "record_path": str(record_path),
    }


def run_contract_on_backend(
    contract: dict,
    circuit: QuantumCircuit,
    backend,
    *,
    record_path: Path,
    execution_mode: str,
    run_options: dict | None = None,
    seed_option: str | None = None,
    seed_bits: int = 64,
    counts_semantics: str | None = None,
    optimization_level: int = 0,
    seed_transpiler: int = 0,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
) -> dict:
    """Measure every scheduled setting on a backend, then apply the contract's tests.

    Each setting is one job with the contract's shot budget. With seed_option, setting
    i also passes {seed_option: job_seed(contract seed, i, seed_bits)}, so a seeded
    backend reproduces its counts; without it the backend's own randomness applies.
    A job whose counts miss the shot budget stops the run.
    """
    run_options = _validated_run_options(run_options, seed_option, seed_bits)
    semantics = backend_counts_semantics(backend, run_options, counts_semantics)
    circuits = setting_circuits(contract, circuit)
    record_path, record = _start_record(
        record_path,
        purpose="contract check",
        backend=backend,
        execution_mode=execution_mode,
        details={
            "contract_sha256": contract_sha256(contract),
            "counts_semantics": semantics,
            "contract": {
                "name": contract["name"],
                "reference_sha256": contract["reference"]["sha256"],
                "schedule": contract["schedule"],
                "shots_per_setting": contract["shots_per_setting"],
                "alpha": contract["alpha"],
                "seed": contract["seed"],
            },
            "circuit_under_test": {
                "name": circuit.name,
                "qpy_sha256": circuit_sha256(circuit),
            },
            "transpilation": {
                "optimization_level": optimization_level,
                "seed_transpiler": seed_transpiler,
            },
            "seed_option": seed_option,
            "seed_bits": seed_bits,
        },
    )
    try:
        if not semantics["eligible_for_parity_tests"]:
            raise ValueError(
                "Parity tests need sampled counts, established as independent "
                f"samples (conversion: {semantics['conversion']}; sampling: "
                f"{semantics['sampling']}). Nothing was submitted."
            )
        plans = _plan_jobs(
            circuits,
            contract["schedule"],
            [measured.name for measured in circuits],
            backend,
            shots=contract["shots_per_setting"],
            seed=contract["seed"],
            run_options=run_options,
            seed_option=seed_option,
            seed_bits=seed_bits,
            optimization_level=optimization_level,
            seed_transpiler=seed_transpiler,
        )
        jobs = _submit_jobs(plans, backend, record, record_path)
        _collect_jobs(
            jobs,
            record,
            record_path,
            num_qubits_by_job=[contract["num_qubits"]] * len(jobs),
            require_requested_shots=True,
            timeout_seconds=timeout_seconds,
            poll_seconds=poll_seconds,
        )
        return _finish_contract_check(contract, record, record_path)
    except (Exception, KeyboardInterrupt) as error:
        _record_failure(record, record_path, error)
        raise


def resume_contract_run(
    contract: dict,
    record_path: Path,
    backend,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
) -> dict:
    """Collect an unfinished run's jobs by recorded ID; nothing is resubmitted."""
    record_path = Path(record_path)
    record = json.loads(record_path.read_text())
    if (
        record.get("format") != RECORD_FORMAT
        or record.get("purpose") != "contract check"
    ):
        raise ValueError("This file is not a PhaseCheck contract-check record.")
    if "contract_sha256" not in record:
        raise ValueError(
            "This record predates whole-contract hashes and cannot be resumed; "
            "collect its jobs by ID manually."
        )
    if record["contract_sha256"] != contract_sha256(contract):
        raise ValueError("The record belongs to a different contract.")
    if not record.get("counts_semantics", {}).get("eligible_for_parity_tests"):
        raise ValueError("The saved run does not establish sampled counts.")
    if record["status"] == "completed":
        raise ValueError("This run is already complete.")
    if len(record["jobs"]) != len(contract["schedule"]) or any(
        entry.get("job_id") is None for entry in record["jobs"]
    ):
        raise ValueError(
            "Not every setting has a job ID. Check the provider's job list before "
            "submitting anything again."
        )
    if describe_backend(backend)["name"] != record["backend"]["name"]:
        raise ValueError("Resume with the backend that ran the original jobs.")
    retrieve_job = getattr(backend, "retrieve_job", None)
    if retrieve_job is None:
        raise ValueError("This backend cannot retrieve jobs by ID.")

    record.setdefault("resumed_utc", []).append(_now())
    record.pop("error", None)
    try:
        jobs = [
            (
                None
                if entry["status"] == "collected"
                else _retrieve(
                    lambda job_id=entry["job_id"]: retrieve_job(job_id),
                    f"Retrieval of job {entry['job_id']}",
                    entry.setdefault("retrieval_errors", []),
                )
            )
            for entry in record["jobs"]
        ]
        _collect_jobs(
            jobs,
            record,
            record_path,
            num_qubits_by_job=[contract["num_qubits"]] * len(jobs),
            require_requested_shots=True,
            timeout_seconds=timeout_seconds,
            poll_seconds=poll_seconds,
        )
        return _finish_contract_check(contract, record, record_path)
    except (Exception, KeyboardInterrupt) as error:
        _record_failure(record, record_path, error)
        raise


def _probe_circuit(
    num_qubits: int, operations: list[tuple[str, int]]
) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits)
    for gate, qubit in operations:
        getattr(circuit, gate)(qubit)
    return circuit


def integration_check(
    backend,
    *,
    record_path: Path,
    execution_mode: str,
    seed: int,
    run_options: dict | None = None,
    seed_option: str | None = None,
    seed_bits: int = 64,
    counts_semantics: str | None = None,
    shots: int = PROBE_SHOTS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
) -> dict:
    """Check bit mapping and what the returned counts mean on one backend.

    The mapping probes have certain ideal outcomes. On a noisy backend the expected
    outcome should still be the most frequent one. The two duplicate jobs reveal
    whether counts look independently sampled or derived from exact probabilities.
    """
    run_options = _validated_run_options(run_options, seed_option, seed_bits)
    semantics = backend_counts_semantics(backend, run_options, counts_semantics)
    if isinstance(shots, bool) or not isinstance(shots, int) or shots <= 0 or shots % 4:
        raise ValueError("Probe shots must be a positive multiple of 4.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("The probe seed must be a nonnegative integer.")
    probes = [dict(probe) for probe in MAPPING_PROBES] + [
        {"label": f"duplicate-{copy}", **DUPLICATE_PROBE, "expected": None}
        for copy in ("a", "b")
    ]
    circuits = []
    for probe in probes:
        num_qubits = len(probe["basis"])
        measured = measurement_circuit(
            _probe_circuit(num_qubits, probe["operations"]), probe["basis"]
        )
        measured.name = f"probe-{probe['label']}"
        circuits.append(measured)
    record_path, record = _start_record(
        record_path,
        purpose="integration check",
        backend=backend,
        execution_mode=execution_mode,
        details={
            "counts_semantics": semantics,
            "probes": [
                {
                    "label": probe["label"],
                    "operations": probe["operations"],
                    "basis": probe["basis"],
                    "expected": probe["expected"],
                }
                for probe in probes
            ],
            "seed": seed,
            "seed_option": seed_option,
            "seed_bits": seed_bits,
        },
    )
    try:
        plans = _plan_jobs(
            circuits,
            [probe["basis"] for probe in probes],
            [probe["label"] for probe in probes],
            backend,
            shots=shots,
            seed=seed,
            run_options=run_options,
            seed_option=seed_option,
            seed_bits=seed_bits,
            optimization_level=0,
            seed_transpiler=0,
        )
        jobs = _submit_jobs(plans, backend, record, record_path)
        _collect_jobs(
            jobs,
            record,
            record_path,
            num_qubits_by_job=[len(probe["basis"]) for probe in probes],
            require_requested_shots=False,
            timeout_seconds=timeout_seconds,
            poll_seconds=poll_seconds,
        )
    except (Exception, KeyboardInterrupt) as error:
        _record_failure(record, record_path, error)
        raise

    entries = record["jobs"]
    mapping = []
    for probe, entry in zip(probes[: len(MAPPING_PROBES)], entries):
        most_frequent = max(entry["counts"], key=entry["counts"].get)
        mapping.append(
            {
                "label": probe["label"],
                "basis": probe["basis"],
                "expected": probe["expected"],
                "most_frequent": most_frequent,
                "expected_fraction": entry["counts"].get(probe["expected"], 0)
                / entry["actual_shots"],
                "consistent": most_frequent == probe["expected"],
            }
        )
    duplicates = [entry["counts"] for entry in entries[len(MAPPING_PROBES) :]]
    exact_uniform_counts = {outcome: shots // 4 for outcome in ("00", "01", "10", "11")}
    shots_match = all(entry["actual_shots"] == shots for entry in entries)
    findings = {
        "counts_semantics": semantics,
        "mapping": mapping,
        "mapping_consistent": all(row["consistent"] for row in mapping),
        "all_requested_shots_returned": shots_match,
        "duplicate_counts": duplicates,
        "duplicates_identical": duplicates[0] == duplicates[1],
        "duplicates_equal_exact_probabilities_times_shots": all(
            counts == exact_uniform_counts for counts in duplicates
        ),
    }
    # An ineligible route comes first: matching totals cannot establish sampling.
    if not semantics["eligible_for_parity_tests"]:
        observation = (
            "Parity tests are refused on this route even when totals match "
            f"(conversion: {semantics['conversion']}; sampling: "
            f"{semantics['sampling']})."
        )
    elif not shots_match:
        observation = (
            "Some jobs returned a total different from the requested shots, "
            "consistent with counts rounded from probabilities rather than drawn "
            "as shots."
        )
    elif findings["duplicates_identical"]:
        observation = (
            "Duplicate jobs returned identical counts. Treat counts as possibly "
            "derived from exact probabilities until the provider documents its "
            "sampling."
        )
    else:
        observation = (
            "Duplicate jobs returned different counts, consistent with sampling."
        )
    findings["result_meaning_observation"] = observation
    record.update(status="completed", findings=findings, finished_utc=_now())
    _write_record(record_path, record)
    return findings | {"record_path": str(record_path)}
