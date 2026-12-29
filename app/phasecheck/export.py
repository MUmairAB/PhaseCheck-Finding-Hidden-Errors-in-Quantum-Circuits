"""Versioned JSON contracts and generated pytest checks for a reference preparation.

A contract fixes what "matches the reference" means at a declared budget: the
reference preparation (QPY, hash-checked), the measurement schedule, exact reference
probabilities, alpha, shots per setting, and the local sampling seed. Loading rejects
corrupt or incompatible contracts before any comparison runs. Checks reuse the existing
sampler and parity tests; passing means no discrepancy was detected at this budget.
"""

from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
import platform

import numpy as np
from qiskit import QuantumCircuit, qpy

from phasecheck.execution import MAX_QUBITS, ideal_probabilities, sample_counts
from phasecheck.statistics import MeasurementBatch, compare_measurements

CONTRACT_FORMAT = "phasecheck-contract"
CONTRACT_FORMAT_VERSION = 1
CONTRACT_FILE = "contract.json"
REFERENCE_FILE = "reference.qpy"
TEST_FILE = "test_phasecheck_contract.py"
CIRCUIT_UNDER_TEST_VARIABLE = "PHASECHECK_CIRCUIT_QPY"
RESULT_PATH_VARIABLE = "PHASECHECK_RESULT_JSON"
# Stored and recomputed reference probabilities must agree this closely.
PROBABILITY_TOLERANCE = 1e-12
BIT_CONVENTION = {
    "basis_axes": "q0-first: character i of a basis label measures qubit i",
    "outcome_bits": "q0-right: displayed bitstrings read q[n-1] ... q0",
}
EXECUTION_MODE = "sampled ideal local simulation"
SAMPLER = "phasecheck.execution.sample_counts (Qiskit Statevector sampling)"
SEED_DERIVATION = "SeedSequence([seed, setting_index]).generate_state(1, uint64)[0]"

GENERATED_TEST = '''"""Generated PhaseCheck regression check ({format} v{version}).

By default this checks the stored reference preparation with the recorded local
sampling seed. Run it with the app folder of the PhaseCheck repository on the path:

    PYTHONPATH=/path/to/PhaseCheck/app python -m pytest <this folder>

Set {variable}=/path/to/circuit.qpy to check your own circuit
instead of the stored reference.

Execution is sampled ideal local simulation. Passing means no discrepancy was
detected at this budget; it does not prove the circuits are equivalent. A correct
circuit with non-deterministic parities can still fail as an alpha-controlled alarm.
"""

import json
import os
from pathlib import Path
import sys

from qiskit import qpy

from phasecheck.explanations import explain_comparison
from phasecheck.export import check_circuit_against_contract, load_contract

CONTRACT_PATH = Path(__file__).with_name("{contract_file}")


def imported_phasecheck_files():
    # Reported with the result, so a runner can confirm which source was tested.
    return sorted(
        str(Path(module.__file__).resolve())
        for name, module in list(sys.modules.items())
        if name.split(".")[0] == "phasecheck" and getattr(module, "__file__", None)
    )


def circuit_under_test(reference):
    circuit_path = os.environ.get("{variable}")
    if not circuit_path:
        return reference
    with open(circuit_path, "rb") as stream:
        circuits = qpy.load(stream)
    assert len(circuits) == 1, "Supply exactly one circuit in the QPY file."
    return circuits[0]


def test_circuit_under_test_matches_the_reference_contract():
    contract, reference = load_contract(CONTRACT_PATH)
    result = check_circuit_against_contract(contract, circuit_under_test(reference))
    explanations = explain_comparison(result["comparison"])
    result_path = os.environ.get("{result_variable}")
    if result_path:
        Path(result_path).write_text(json.dumps({{
            "detected": result["detected"],
            "verdict": result["verdict"],
            "explanations": explanations,
            "phasecheck_files": imported_phasecheck_files(),
        }}, allow_nan=False) + "\\n")
    assert not result["detected"], "\\n".join(explanations)
'''


def setting_seed(seed: int, setting_index: int) -> int:
    """Independent 64-bit stream seed for one scheduled setting."""
    return int(
        np.random.SeedSequence([int(seed), int(setting_index)]).generate_state(
            1, dtype=np.uint64
        )[0]
    )


def statistics_plan(num_qubits: int, schedule: list[str], alpha: float) -> dict:
    """The existing decision rule, recorded so a check cannot silently weaken it."""
    distinct_bases = list(dict.fromkeys(schedule))
    num_tests = len(distinct_bases) * (2**num_qubits - 1)
    return {
        "test": "exact two-sided binomial test of every nonempty parity",
        "pooling": "repeated identical bases are pooled before testing",
        "multiple_testing": "Bonferroni over distinct bases times nonempty parities",
        "distinct_bases": distinct_bases,
        "num_tests": num_tests,
        "per_test_alpha": float(alpha / num_tests),
    }


def _source_hashes() -> dict:
    return {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(__file__).parent.glob("*.py"))
    }


def _validate_budget(shots, alpha, seed) -> None:
    if isinstance(shots, bool) or not isinstance(shots, Integral) or shots <= 0:
        raise ValueError("Shots per setting must be a positive integer.")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, Real)
        or not isfinite(alpha)
        or not 0 < alpha < 1
    ):
        raise ValueError("alpha must be a finite number strictly between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("The sampling seed must be a nonnegative integer.")


def _validate_schedule(schedule, num_qubits: int) -> None:
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("The schedule must be a nonempty list of basis labels.")
    for basis in schedule:
        if (
            not isinstance(basis, str)
            or len(basis) != num_qubits
            or any(axis not in "XYZ" for axis in basis)
        ):
            raise ValueError("Each basis needs one uppercase X, Y or Z per qubit.")


def export_contract(
    reference: QuantumCircuit,
    schedule: list[str],
    output_dir: Path,
    *,
    seed: int,
    shots: int = 1024,
    alpha: float = 0.05,
    name: str = "reference",
) -> dict:
    """Write contract, reference QPY and a generated pytest file to a new directory."""
    output_dir = Path(output_dir)
    _validate_budget(shots, alpha, seed)
    _validate_schedule(schedule, reference.num_qubits)
    if not isinstance(name, str) or not name:
        raise ValueError("Give the contract a nonempty name.")
    # Exact probabilities validate the preparation before anything is written.
    expected_probabilities = {
        basis: ideal_probabilities(reference, basis)
        for basis in dict.fromkeys(schedule)
    }
    output_dir.mkdir(parents=True, exist_ok=False)

    reference_path = output_dir / REFERENCE_FILE
    with reference_path.open("wb") as stream:
        qpy.dump(reference, stream)
    contract = {
        "format": CONTRACT_FORMAT,
        "format_version": CONTRACT_FORMAT_VERSION,
        "name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "num_qubits": reference.num_qubits,
        "reference": {
            "file": REFERENCE_FILE,
            "sha256": sha256(reference_path.read_bytes()).hexdigest(),
            "operation_counts": dict(reference.count_ops()),
        },
        "schedule": list(schedule),
        "bit_convention": BIT_CONVENTION,
        "expected_probabilities": expected_probabilities,
        "alpha": float(alpha),
        "shots_per_setting": int(shots),
        "seed": int(seed),
        "seed_derivation": SEED_DERIVATION,
        "statistics": statistics_plan(reference.num_qubits, schedule, alpha),
        "provenance": {
            "execution_mode": EXECUTION_MODE,
            "sampler": SAMPLER,
            "remote_execution_verified": False,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                package: metadata.version(package)
                for package in ("qiskit", "numpy", "scipy")
            },
            "phasecheck_source_sha256": _source_hashes(),
        },
    }
    (output_dir / CONTRACT_FILE).write_text(
        json.dumps(contract, indent=2, allow_nan=False) + "\n"
    )
    (output_dir / TEST_FILE).write_text(
        GENERATED_TEST.format(
            format=CONTRACT_FORMAT,
            version=CONTRACT_FORMAT_VERSION,
            variable=CIRCUIT_UNDER_TEST_VARIABLE,
            result_variable=RESULT_PATH_VARIABLE,
            contract_file=CONTRACT_FILE,
        )
    )
    return contract


def _validate_distribution(distribution, num_qubits: int) -> None:
    outcomes = {format(index, f"0{num_qubits}b") for index in range(2**num_qubits)}
    if not isinstance(distribution, dict) or set(distribution) != outcomes:
        raise ValueError("Each stored distribution must list every outcome bitstring.")
    values = list(distribution.values())
    if any(
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError("Stored probabilities must be finite and nonnegative.")
    if abs(sum(values) - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError("Stored probabilities must sum to one within 1e-12.")


def load_contract(contract_path: Path) -> tuple[dict, QuantumCircuit]:
    """Validate a contract and its hash-checked reference before returning both."""
    contract_path = Path(contract_path)
    try:
        contract = json.loads(contract_path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError("The contract is not valid JSON.") from error
    if not isinstance(contract, dict):
        raise ValueError("The contract must be a JSON object.")
    if contract.get("format") != CONTRACT_FORMAT:
        raise ValueError("This file is not a PhaseCheck contract.")
    if (
        type(contract.get("format_version")) is not int
        or contract["format_version"] != CONTRACT_FORMAT_VERSION
    ):
        raise ValueError("Unsupported PhaseCheck contract version.")
    num_qubits = contract.get("num_qubits")
    if (
        isinstance(num_qubits, bool)
        or not isinstance(num_qubits, int)
        or not 1 <= num_qubits <= MAX_QUBITS
    ):
        raise ValueError(
            f"The contract needs an integer qubit count from 1 to {MAX_QUBITS}."
        )
    _validate_schedule(contract.get("schedule"), num_qubits)
    _validate_budget(
        contract.get("shots_per_setting"), contract.get("alpha"), contract.get("seed")
    )
    if contract.get("seed_derivation") != SEED_DERIVATION:
        raise ValueError("The contract uses an unsupported seed derivation.")
    if contract.get("bit_convention") != BIT_CONVENTION:
        raise ValueError("The contract uses an unsupported bit convention.")
    expected = contract.get("expected_probabilities")
    distinct_bases = list(dict.fromkeys(contract["schedule"]))
    if not isinstance(expected, dict) or set(expected) != set(distinct_bases):
        raise ValueError("Stored probabilities must cover exactly the scheduled bases.")
    for distribution in expected.values():
        _validate_distribution(distribution, num_qubits)
    if contract.get("statistics") != statistics_plan(
        num_qubits, contract["schedule"], contract["alpha"]
    ):
        raise ValueError("The recorded decision rule differs from the existing one.")

    # Check the hash before parsing QPY so a tampered file is never loaded.
    reference_record = contract.get("reference")
    if (
        not isinstance(reference_record, dict)
        or reference_record.get("file") != REFERENCE_FILE
    ):
        raise ValueError("The contract must name its reference QPY file.")
    reference_path = contract_path.with_name(REFERENCE_FILE)
    if not reference_path.is_file():
        raise ValueError("The contract's reference QPY file is missing.")
    reference_digest = sha256(reference_path.read_bytes()).hexdigest()
    if reference_digest != reference_record.get("sha256"):
        raise ValueError("The reference QPY file does not match the contract hash.")
    with reference_path.open("rb") as stream:
        circuits = qpy.load(stream)
    if len(circuits) != 1 or circuits[0].num_qubits != num_qubits:
        raise ValueError("The reference QPY must hold one circuit of the stated width.")
    reference = circuits[0]
    for basis, distribution in expected.items():
        recomputed = ideal_probabilities(reference, basis)
        if max(abs(recomputed[key] - distribution[key]) for key in recomputed) > (
            PROBABILITY_TOLERANCE
        ):
            raise ValueError("Stored probabilities do not match the reference circuit.")
    return contract, reference


def sample_contract_settings(contract: dict, circuit: QuantumCircuit) -> list[dict]:
    """Sample every scheduled setting locally, keeping repeats and their own seeds."""
    if circuit.num_qubits != contract["num_qubits"]:
        raise ValueError("The circuit under test has a different qubit count.")
    settings = []
    for setting_index, basis in enumerate(contract["schedule"]):
        seed = setting_seed(contract["seed"], setting_index)
        counts = sample_counts(circuit, basis, contract["shots_per_setting"], seed)
        settings.append(
            {
                "basis": basis,
                "seed": seed,
                "requested_shots": contract["shots_per_setting"],
                "actual_shots": sum(counts.values()),
                "counts": counts,
            }
        )
    return settings


def check_counts_against_contract(contract: dict, settings: list[dict]) -> dict:
    """Apply the contract's parity tests to one counts record per scheduled setting."""
    schedule = contract["schedule"]
    if not isinstance(settings, list) or len(settings) != len(schedule):
        raise ValueError("Supply exactly one counts record per scheduled setting.")
    for setting, basis in zip(settings, schedule):
        if not isinstance(setting, dict) or setting.get("basis") != basis:
            raise ValueError("Counts records must follow the schedule's basis order.")
        counts = setting.get("counts")
        if not isinstance(counts, dict) or any(
            isinstance(count, bool) or not isinstance(count, Integral)
            for count in counts.values()
        ):
            raise ValueError("Counts must map outcome bitstrings to integers.")
        if sum(counts.values()) != contract["shots_per_setting"]:
            raise ValueError("Each setting must use the contract's shot budget.")
    batches = [
        MeasurementBatch(setting["basis"], setting["counts"]) for setting in settings
    ]
    expected = contract["expected_probabilities"]
    comparison = compare_measurements(
        {basis: expected[basis] for basis in dict.fromkeys(schedule)},
        batches,
        contract["alpha"],
    )
    # A check must never test fewer observables or use a looser per-test alpha.
    plan = contract["statistics"]
    if (
        comparison["num_tests"] != plan["num_tests"]
        or comparison["per_test_alpha"] != plan["per_test_alpha"]
    ):
        raise RuntimeError(
            "The comparison does not match the contract's decision rule."
        )
    return {
        "detected": comparison["detected"],
        "verdict": comparison["verdict"],
        "comparison": comparison,
        "settings": settings,
    }


def check_circuit_against_contract(contract: dict, circuit: QuantumCircuit) -> dict:
    """Sample a circuit under test with the recorded seeds and apply the contract."""
    result = check_counts_against_contract(
        contract, sample_contract_settings(contract, circuit)
    )
    return result | {"execution_mode": EXECUTION_MODE, "sampler": SAMPLER}
