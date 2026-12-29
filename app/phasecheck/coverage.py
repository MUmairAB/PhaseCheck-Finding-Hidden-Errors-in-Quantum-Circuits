"""Exact coverage map: which single-edit mutants of a reference a schedule can see.

Visibility is exact and ideal: a mutant is visible when some scheduled basis
distribution differs from the reference. It says nothing about finite-shot power
for small changes, noisy devices, or faults outside the enumerated edit classes.
"""

from itertools import product

from qiskit import QuantumCircuit

from phasecheck.execution import ideal_state, state_probabilities
from phasecheck.states import pure_state_trace_distance

# Same input-equivalence threshold as the frozen fixture evaluator.
EQUIVALENCE_TOLERANCE = 1e-8
# Total variation above this counts as a visible change in a basis.
VISIBILITY_TOLERANCE = 1e-9
ROTATION_GATES = {"rx", "ry", "rz", "p"}


def _rebuild(reference: QuantumCircuit, edit: dict) -> QuantumCircuit:
    mutated = reference.copy_empty_like()
    for index, instruction in enumerate(reference.data):
        qubits = [reference.find_bit(qubit).index for qubit in instruction.qubits]
        operation = instruction.operation
        if index == edit["index"]:
            if edit["kind"] == "delete":
                continue
            if edit["kind"] == "reverse_cx":
                qubits = list(reversed(qubits))
            if edit["kind"] == "negate_angle":
                operation = operation.copy()
                operation.params = [-float(operation.params[0])]
        mutated.append(operation, qubits)
        if index == edit["index"] and edit["kind"] == "insert_z":
            mutated.z(edit["qubit"])
    return mutated


def single_edit_mutants(reference: QuantumCircuit) -> list[dict]:
    """Delete each gate, negate each rotation, reverse each CX, or add Z after each gate.

    Enumeration order is deterministic, by instruction index and then edit kind.
    """
    if reference.num_parameters:
        raise ValueError("Bind every parameter before enumerating mutants.")
    mutants = []
    for index, instruction in enumerate(reference.data):
        name = instruction.operation.name
        qubits = [reference.find_bit(qubit).index for qubit in instruction.qubits]
        edits = [{"kind": "delete", "index": index}]
        if name in ROTATION_GATES:
            edits.append({"kind": "negate_angle", "index": index})
        if name == "cx":
            edits.append({"kind": "reverse_cx", "index": index})
        edits.extend(
            {"kind": "insert_z", "index": index, "qubit": qubit} for qubit in qubits
        )
        for edit in edits:
            suffix = f":q{edit['qubit']}" if "qubit" in edit else ""
            mutants.append(
                {
                    "mutant_id": f"{edit['kind']}@{index}{suffix}",
                    "edit": edit,
                    "gate": name,
                    "gate_qubits": qubits,
                    "circuit": _rebuild(reference, edit),
                }
            )
    return mutants


def _total_variation(first: dict, second: dict) -> float:
    return 0.5 * sum(abs(first[outcome] - second[outcome]) for outcome in first)


def coverage_map(reference: QuantumCircuit, schedule: list[str], mutants=None) -> dict:
    """Classify each mutant as input_equivalent, visible, or blind for this schedule.

    Blind mutants list the local Pauli bases that would reveal them in ideal simulation,
    ordered by total variation. Those suggestions are not a validated detection claim.
    """
    num_qubits = reference.num_qubits
    if not schedule or any(
        not isinstance(basis, str)
        or len(basis) != num_qubits
        or any(axis not in "XYZ" for axis in basis)
        for basis in schedule
    ):
        raise ValueError(
            "Supply one X, Y or Z axis per qubit for every scheduled basis."
        )
    reference_state = ideal_state(reference)
    all_bases = ["".join(axes) for axes in product("XYZ", repeat=num_qubits)]
    reference_probabilities = {
        basis: state_probabilities(reference_state, basis) for basis in all_bases
    }

    rows = []
    for mutant in single_edit_mutants(reference) if mutants is None else mutants:
        state = ideal_state(mutant["circuit"])
        distance = pure_state_trace_distance(reference_state, state)
        row = {
            "mutant_id": mutant["mutant_id"],
            "gate": mutant["gate"],
            "gate_qubits": mutant["gate_qubits"],
            "trace_distance": distance,
        }
        if distance <= EQUIVALENCE_TOLERANCE:
            rows.append(row | {"status": "input_equivalent", "revealing_bases": []})
            continue
        variation = {
            basis: _total_variation(
                reference_probabilities[basis], state_probabilities(state, basis)
            )
            for basis in all_bases
        }
        revealing = sorted(
            (basis for basis in all_bases if variation[basis] > VISIBILITY_TOLERANCE),
            key=lambda basis: (-variation[basis], basis),
        )
        scheduled_variation = max(variation[basis] for basis in schedule)
        rows.append(
            row
            | {
                "status": (
                    "visible" if scheduled_variation > VISIBILITY_TOLERANCE else "blind"
                ),
                "largest_scheduled_variation": scheduled_variation,
                "revealing_bases": revealing,
            }
        )

    counts = {status: 0 for status in ("visible", "blind", "input_equivalent")}
    for row in rows:
        counts[row["status"]] += 1
    return {
        "schedule": list(schedule),
        "counts": counts,
        "mutants": rows,
        "meaning": "exact ideal visibility of single-edit mutants; not finite-shot power",
    }
