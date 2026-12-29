"""Frozen small-circuit fixtures and an evaluator isolated from test selection."""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from phasecheck.execution import ideal_state
from phasecheck.states import pure_state_trace_distance

FAMILIES = ("ghz", "graph", "uncompute")
SPLITS = {"development": (1101, 4), "evaluation": (2201, 6)}
ANGLE_NUMERATORS = {
    "development": (1, 3, 5, 7, 9, 11, 13, 15),
    "evaluation": (2, 4, 6, 8, 10, 12, 14),
}
EQUIVALENCE_TOLERANCE = 1e-8
REVIEW_MINIMUM = 1e-9
REVIEW_TOLERANCE = 1e-7
Z_INVISIBILITY_TOLERANCE = 1e-12


@dataclass
class Fixture:
    reference_id: str
    family: str
    circuit: QuantumCircuit
    metadata: dict


def _gate_record(circuit: QuantumCircuit, index: int) -> dict:
    instruction = circuit.data[index]
    return {
        "index": index,
        "gate": instruction.operation.name,
        "qubits": [circuit.find_bit(qubit).index for qubit in instruction.qubits],
        "parameters": [float(parameter) for parameter in instruction.operation.params],
    }


def generate_fixtures(split: str) -> list[Fixture]:
    """Return 12 development or 18 evaluation references in interleaved family order."""
    if split not in SPLITS:
        raise ValueError("split must be 'development' or 'evaluation'.")
    master_seed, references_per_family = SPLITS[split]
    fixtures = []
    for family_index_in_split in range(references_per_family):
        for family_index, family in enumerate(FAMILIES):
            entropy = [master_seed, family_index_in_split, family_index, 0]
            generator = np.random.default_rng(np.random.SeedSequence(entropy))
            num_qubits = 2 + family_index_in_split % 4
            wire_order = [int(qubit) for qubit in generator.permutation(num_qubits)]
            reference_id = f"{split}-{family}-{family_index_in_split:02d}"
            circuit = QuantumCircuit(num_qubits, name=reference_id)
            metadata = {
                "protocol": "phasecheck-fixtures-v1",
                "split": split,
                "family_index_in_split": family_index_in_split,
                "generator_seed_entropy": entropy,
                "mutation_seed_entropy": [
                    master_seed,
                    family_index_in_split,
                    family_index,
                    1,
                ],
                "wire_order": wire_order,
                "basis_order": "q0, q1, ...",
                "state_index_order": "q[n-1] ... q0",
                "compilation": "none; logical state-preparation gates",
                "angle_denominator": 16,
                "angle_numerators_used": [],
                "compute_gate_indices": [],
                "uncompute_gate_indices": [],
            }

            def draw_angle() -> float:
                numerator = int(generator.choice(ANGLE_NUMERATORS[split]))
                metadata["angle_numerators_used"].append(numerator)
                return float(numerator * np.pi / 16)

            if family == "ghz":
                input_bits = [int(bit) for bit in generator.integers(0, 2, num_qubits)]
                metadata["input"] = {
                    "type": "computational_basis",
                    "bits_q0_first": input_bits,
                }
                for qubit, bit in enumerate(input_bits):
                    if bit:
                        circuit.x(qubit)
                circuit.h(wire_order[0])
                topology = "chain" if generator.integers(0, 2) else "star"
                edges = [
                    [
                        wire_order[index - 1] if topology == "chain" else wire_order[0],
                        wire_order[index],
                    ]
                    for index in range(1, num_qubits)
                ]
                metadata["entangling_topology"] = topology
                metadata["edges"] = edges
                for control, target in edges:
                    circuit.cx(control, target)
                for qubit in wire_order:
                    circuit.rz(draw_angle(), qubit)

            elif family == "graph":
                metadata["input"] = {"type": "all_plus"}
                for qubit in range(num_qubits):
                    circuit.h(qubit)
                edges = {
                    tuple(sorted((wire_order[index - 1], wire_order[index])))
                    for index in range(1, num_qubits)
                }
                for first in range(num_qubits):
                    for second in range(first + 1, num_qubits):
                        if (first, second) not in edges and generator.integers(0, 2):
                            edges.add((first, second))
                metadata["edges"] = [list(edge) for edge in sorted(edges)]
                for first, second in sorted(edges):
                    circuit.cz(first, second)
                for qubit in wire_order:
                    circuit.rz(draw_angle(), qubit)
                local_hadamards = [
                    int(bit) for bit in generator.integers(0, 2, num_qubits)
                ]
                metadata["local_hadamards_q0_first"] = local_hadamards
                for qubit, apply_hadamard in enumerate(local_hadamards):
                    if apply_hadamard:
                        circuit.h(qubit)

            else:
                data_qubits, ancilla = wire_order[:-1], wire_order[-1]
                metadata["ancilla"] = ancilla
                metadata["data_qubits"] = data_qubits
                input_factors = []
                for position, qubit in enumerate(data_qubits):
                    preparation = (family_index_in_split + position) % 3
                    if preparation == 0:
                        circuit.h(qubit)
                        input_factors.append({"qubit": qubit, "state": "plus"})
                    elif preparation == 1:
                        circuit.x(qubit)
                        input_factors.append({"qubit": qubit, "state": "one"})
                    else:
                        angle = draw_angle()
                        circuit.ry(angle, qubit)
                        input_factors.append(
                            {"qubit": qubit, "state": "ry_from_zero", "angle": angle}
                        )
                metadata["input"] = {
                    "type": "product",
                    "factors": input_factors,
                    "ancilla_state": "zero",
                }
                for qubit in data_qubits:
                    metadata["compute_gate_indices"].append(len(circuit.data))
                    circuit.cx(qubit, ancilla)
                metadata["parity_phase_gate_index"] = len(circuit.data)
                circuit.rz(draw_angle(), ancilla)
                for qubit in reversed(data_qubits):
                    metadata["uncompute_gate_indices"].append(len(circuit.data))
                    circuit.cx(qubit, ancilla)

            metadata["operations"] = [
                _gate_record(circuit, index) for index in range(len(circuit.data))
            ]
            fixtures.append(Fixture(reference_id, family, circuit, metadata))
    return fixtures


def _mutation_catalog(fixture: Fixture) -> list[dict]:
    circuit = fixture.circuit
    generator = np.random.default_rng(
        np.random.SeedSequence(fixture.metadata.get("mutation_seed_entropy", [0]))
    )
    single_gates = [
        index
        for index, instruction in enumerate(circuit.data)
        if instruction.operation.num_qubits == 1
    ]
    entangling_gates = [
        index
        for index, instruction in enumerate(circuit.data)
        if instruction.operation.name in ("cx", "cz")
    ]
    controlled_x_gates = [
        index
        for index in entangling_gates
        if circuit.data[index].operation.name == "cx"
    ]
    rotation_gates = [
        index
        for index, instruction in enumerate(circuit.data)
        if instruction.operation.name in ("rx", "ry", "rz", "p")
    ]
    uncompute_gates = list(fixture.metadata.get("uncompute_gate_indices", []))
    if any(
        not isinstance(index, int)
        or not 0 <= index < len(circuit.data)
        or circuit.data[index].operation.name != "cx"
        for index in uncompute_gates
    ):
        raise ValueError(
            "Declared uncompute locations must identify reference CX gates."
        )
    if fixture.family != "uncompute":
        uncompute_gates = []
    entangling_gates = [
        index for index in entangling_gates if index not in uncompute_gates
    ]

    def choose_location(locations: list[int]) -> int | None:
        return int(generator.choice(locations)) if locations else None

    rotation = choose_location(rotation_gates)
    entangler = choose_location(entangling_gates)
    controlled_x = choose_location(controlled_x_gates)
    uncompute = choose_location(uncompute_gates)
    first_single = choose_location(single_gates)
    second_single = choose_location(
        [index for index in single_gates if index != first_single]
    )
    final_phase_qubit = int(generator.integers(circuit.num_qubits))
    insertion_position = int(generator.integers(len(circuit.data) + 1))
    insertion_qubit = int(generator.integers(circuit.num_qubits))
    split = fixture.metadata.get("split", "development")
    phase_numerator = int(generator.choice(ANGLE_NUMERATORS[split]))

    descriptions = [
        ("phase_sign", "negate_angle", rotation, {}),
        ("gate_deletion", "delete", entangler, {}),
        ("control_target_swap", "reverse_cx", controlled_x, {}),
        ("omitted_uncomputation", "delete", uncompute, {}),
        (
            "phase_insertion",
            "insert_z",
            len(circuit.data),
            {"qubit": final_phase_qubit},
        ),
        ("gate_deletion", "delete", first_single, {}),
        (
            "phase_insertion",
            "insert_rz",
            insertion_position,
            {
                "qubit": insertion_qubit,
                "angle": float(phase_numerator * np.pi / 16),
                "angle_numerator": phase_numerator,
                "angle_denominator": 16,
            },
        ),
        ("gate_deletion", "delete", second_single, {}),
    ]
    return [
        {
            "candidate_id": f"m{candidate_index:02d}",
            "fault_type": fault_type,
            "gate_location": location,
            "metadata": {
                "action": action,
                "location_convention": "zero-based reference instruction; insertions occur before this boundary",
                "reference_gate": (
                    _gate_record(circuit, location)
                    if location is not None and location < len(circuit.data)
                    else None
                ),
                **details,
            },
        }
        for candidate_index, (fault_type, action, location, details) in enumerate(
            descriptions
        )
    ]


def _apply_mutation(circuit: QuantumCircuit, candidate: dict) -> QuantumCircuit:
    location = candidate["gate_location"]
    action = candidate["metadata"]["action"]
    mutated = QuantumCircuit(
        circuit.num_qubits, name=f"{circuit.name}-{candidate['candidate_id']}"
    )
    mutated.global_phase = circuit.global_phase
    for index in range(len(circuit.data) + 1):
        if index == location and action.startswith("insert"):
            qubit = candidate["metadata"]["qubit"]
            if action == "insert_z":
                mutated.z(qubit)
            else:
                mutated.rz(candidate["metadata"]["angle"], qubit)
        if index == len(circuit.data):
            break
        instruction = circuit.data[index]
        qubits = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        if index == location and action == "delete":
            continue
        if index == location and action == "reverse_cx":
            mutated.cx(qubits[1], qubits[0])
            continue
        operation = instruction.operation.copy()
        if index == location and action == "negate_angle":
            operation.params = [-float(operation.params[0])]
        mutated.append(operation, qubits)
    return mutated


def evaluate_fixture(fixture: Fixture) -> dict:
    """Label fixed mutations using exact states after schedules have been frozen.

    The selector must not receive this function's results, candidate metadata,
    or case circuits. Eligibility concerns this fixture's declared input only.
    """
    if fixture.family not in FAMILIES or not 2 <= fixture.circuit.num_qubits <= 5:
        raise ValueError("Fixtures require a known family and 2–5 qubits.")
    reference_state = ideal_state(fixture.circuit)
    reference_probabilities = np.abs(reference_state.data) ** 2

    def state_metrics(circuit: QuantumCircuit) -> dict:
        state = ideal_state(circuit)
        trace_distance = pure_state_trace_distance(reference_state, state)
        z_total_variation = float(
            np.sum(np.abs(reference_probabilities - np.abs(state.data) ** 2)) / 2
        )
        return {
            "trace_distance": trace_distance,
            "z_total_variation": z_total_variation,
            "z_invisible": z_total_variation <= Z_INVISIBILITY_TOLERANCE,
        }

    equivalent = fixture.circuit.copy()
    equivalent.global_phase = float(equivalent.global_phase) + 0.37
    equivalent.x(0)
    equivalent.x(0)
    cases = []
    for control_name, circuit in [
        ("clean", fixture.circuit.copy()),
        ("equivalent", equivalent),
    ]:
        metrics = state_metrics(circuit)
        if metrics["trace_distance"] > EQUIVALENCE_TOLERANCE:
            raise RuntimeError(
                "A constructed control failed its state-equivalence check."
            )
        cases.append(
            {
                "case_id": f"{fixture.reference_id}:{control_name}",
                "kind": "control",
                "fault_type": control_name,
                "circuit": circuit,
                "review_required": False,
                **metrics,
            }
        )

    candidates = _mutation_catalog(fixture)
    selected_count = 0
    for candidate in candidates:
        candidate.update({"selected": False, "review_required": False})
        if candidate["gate_location"] is None:
            candidate.update(
                {
                    "status": "inapplicable",
                    "trace_distance": None,
                    "z_total_variation": None,
                    "z_invisible": None,
                }
            )
            candidate["metadata"][
                "reason"
            ] = "No applicable distinct reference gate exists."
            continue
        mutated = _apply_mutation(fixture.circuit, candidate)
        metrics = state_metrics(mutated)
        candidate.update(metrics)
        candidate["review_required"] = (
            REVIEW_MINIMUM <= metrics["trace_distance"] <= REVIEW_TOLERANCE
        )
        if metrics["trace_distance"] <= EQUIVALENCE_TOLERANCE:
            candidate["status"] = "excluded_input_equivalent"
        elif selected_count < 4:
            candidate["status"] = "selected"
            candidate["selected"] = True
            selected_count += 1
            cases.append(
                {
                    "case_id": f"{fixture.reference_id}:{candidate['candidate_id']}",
                    "candidate_id": candidate["candidate_id"],
                    "kind": "fault",
                    "fault_type": candidate["fault_type"],
                    "circuit": mutated,
                    "review_required": candidate["review_required"],
                    **metrics,
                }
            )
        else:
            candidate["status"] = "eligible_not_selected"
    return {
        "reference_id": fixture.reference_id,
        "candidates": candidates,
        "cases": cases,
        "equivalence_tolerance": EQUIVALENCE_TOLERANCE,
        "review_minimum": REVIEW_MINIMUM,
        "review_tolerance": REVIEW_TOLERANCE,
        "z_invisibility_tolerance": Z_INVISIBILITY_TOLERANCE,
        "review_required": any(
            candidate["review_required"] for candidate in candidates
        ),
    }
