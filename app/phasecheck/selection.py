"""Choose bounded measurement schedules using only a clean preparation."""

from itertools import product
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit

from phasecheck.execution import ideal_state, state_probabilities
from phasecheck.states import pure_state_trace_distance

SELECTION_SEED = 3301
MAX_SURROGATES = 24
MAX_BASES = 64
EQUIVALENCE_TOLERANCE = 1e-8


def fixed_schedule(num_qubits: int) -> list[str]:
    if isinstance(num_qubits, bool) or num_qubits not in range(2, 6):
        raise ValueError("The benchmark supports 2–5 qubits.")
    return [
        "Z" * num_qubits,
        "X" * num_qubits,
        "Y" * num_qubits,
        "".join("XY"[qubit % 2] for qubit in range(num_qubits)),
    ]


def candidate_bases(num_qubits: int, seed: int) -> list[str]:
    required = fixed_schedule(num_qubits)
    all_bases = ["".join(axes) for axes in product("XYZ", repeat=num_qubits)]
    if len(all_bases) <= MAX_BASES:
        return all_bases
    remaining = sorted(set(all_bases) - set(required))
    selected = np.random.default_rng(seed).choice(
        remaining, size=MAX_BASES - len(required), replace=False
    )
    return sorted(required + selected.tolist())


def random_schedule(num_qubits: int, seed: int) -> list[str]:
    fixed_schedule(num_qubits)
    bases = ["".join(axes) for axes in product("XYZ", repeat=num_qubits)]
    return np.random.default_rng(seed).choice(bases, size=4, replace=False).tolist()


def greedy_schedule(bases: list[str], separations: np.ndarray) -> list[str]:
    """Maximize summed best surrogate separation, breaking exact ties by basis."""
    separations = np.asarray(separations, dtype=float)
    if (
        len(bases) < 4
        or len(set(bases)) != len(bases)
        or separations.ndim != 2
        or separations.shape[0] != len(bases)
        or separations.shape[1] == 0
        or not np.all(np.isfinite(separations))
        or np.any(separations < 0)
        or np.any(separations > 1 + 1e-12)
    ):
        raise ValueError(
            "Supply distinct bases and a finite basis-by-surrogate TV matrix."
        )
    best_separations = np.zeros(separations.shape[1])
    available = sorted(range(len(bases)), key=lambda index: bases[index])
    selected = []
    for _ in range(4):
        # Maximizing the new total is equivalent to maximizing its marginal gain.
        chosen = max(
            available,
            key=lambda index: float(
                np.maximum(best_separations, separations[index]).sum()
            ),
        )
        selected.append(bases[chosen])
        best_separations = np.maximum(best_separations, separations[chosen])
        available.remove(chosen)
    return selected


def _surrogate_circuits(reference: QuantumCircuit, seed: int):
    """Cycle four mutation types; every random choice depends only on the reference."""
    generator = np.random.default_rng(seed)
    instructions = list(reference.data)
    cx_locations = [
        index for index, item in enumerate(instructions) if item.operation.name == "cx"
    ]
    angle_locations = [
        index
        for index, item in enumerate(instructions)
        if item.operation.name in {"rx", "ry", "rz", "p"}
    ]
    for index in range(MAX_SURROGATES):
        kind = ["delete", "insert_phase", "reverse_cx", "negate_angle"][index % 4]
        locations = (
            cx_locations
            if kind == "reverse_cx"
            else (
                angle_locations
                if kind == "negate_angle"
                else list(range(len(instructions)))
            )
        )
        record = {"surrogate_id": index, "kind": kind}
        if not locations and kind != "insert_phase":
            yield record | {"status": "inapplicable"}, None
            continue
        location = int(generator.choice(locations)) if locations else 0
        if kind == "insert_phase":
            location = int(generator.integers(len(instructions) + 1))
        record["location"] = location
        mutated = reference.copy_empty_like()
        for position in range(len(instructions) + 1):
            if kind == "insert_phase" and position == location:
                qubit = int(generator.integers(reference.num_qubits))
                angle = float(generator.choice([-1, 1]) * generator.uniform(0.2, 2.8))
                mutated.rz(angle, qubit)
                record.update(qubit=qubit, angle=angle)
            if position == len(instructions):
                break
            instruction = instructions[position]
            operation = instruction.operation
            qubits = [reference.find_bit(qubit).index for qubit in instruction.qubits]
            if position == location:
                if kind == "delete":
                    continue
                if kind == "reverse_cx":
                    qubits = list(reversed(qubits))
                if kind == "negate_angle":
                    operation = operation.copy()
                    operation.params = [-float(operation.params[0])]
            mutated.append(operation, qubits)
        yield record, mutated


def select_measurements(
    reference: QuantumCircuit, seed: int, timeout_seconds: float = 30.0
) -> dict:
    """Return a schedule and audit data, without access to evaluated faults or counts."""
    started = perf_counter()

    def check_time():
        if perf_counter() - started > timeout_seconds:
            raise TimeoutError("Reference selection exceeded its time budget.")

    fixed = fixed_schedule(reference.num_qubits)
    reference_state = ideal_state(reference)
    bases = candidate_bases(reference.num_qubits, seed)
    reference_probabilities = {
        basis: state_probabilities(reference_state, basis) for basis in bases
    }
    surrogate_states, records = [], []
    for record, surrogate in _surrogate_circuits(reference, seed):
        check_time()
        if surrogate is not None:
            state = ideal_state(surrogate)
            distance = pure_state_trace_distance(reference_state, state)
            record["trace_distance"] = distance
            record["status"] = (
                "excluded_input_equivalent"
                if distance <= EQUIVALENCE_TOLERANCE
                else "eligible"
            )
            if record["status"] == "eligible":
                surrogate_states.append(state)
        records.append(record)
    separations = np.zeros((len(bases), len(surrogate_states)))
    for basis_index, basis in enumerate(bases):
        check_time()
        expected = np.array(list(reference_probabilities[basis].values()))
        for surrogate_index, state in enumerate(surrogate_states):
            probabilities = np.array(list(state_probabilities(state, basis).values()))
            separations[basis_index, surrogate_index] = (
                0.5 * np.abs(expected - probabilities).sum()
            )
    schedule = greedy_schedule(bases, separations) if surrogate_states else fixed
    check_time()
    return {
        "schedule": schedule,
        "seed": seed,
        "candidate_bases": bases,
        "surrogates": records,
        "separations": separations.tolist(),
        "reference_probabilities": reference_probabilities,
        "eligible_surrogates": len(surrogate_states),
        "fallback": (
            None if surrogate_states else "no_eligible_surrogates_fixed_schedule"
        ),
        "elapsed_seconds": perf_counter() - started,
    }
