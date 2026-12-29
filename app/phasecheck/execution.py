"""Local ideal probabilities and sampled counts, with explicit basis ordering."""

from numbers import Integral

import numpy as np
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector

MAX_QUBITS = 5
PROBABILITY_TOLERANCE = 1e-12


def _rotate_for_measurement(circuit: QuantumCircuit, basis: str) -> QuantumCircuit:
    if not 1 <= circuit.num_qubits <= MAX_QUBITS:
        raise ValueError(f"Local diagnostics support 1–{MAX_QUBITS} qubits.")
    if circuit.num_clbits or circuit.num_parameters:
        raise ValueError(
            "Provide a bound state-preparation circuit without classical bits."
        )
    if not isinstance(basis, str) or len(basis) != circuit.num_qubits:
        raise ValueError(
            "Supply one measurement axis per qubit, starting with qubit 0."
        )
    if any(axis not in "XYZ" for axis in basis):
        raise ValueError("Measurement axes must be uppercase X, Y, or Z.")
    try:
        is_unitary = Operator(circuit).is_unitary(atol=PROBABILITY_TOLERANCE, rtol=0)
    except QiskitError as error:
        raise ValueError(
            "Only unitary state-preparation circuits are supported."
        ) from error
    if not is_unitary:
        raise ValueError("Only unitary state-preparation circuits are supported.")

    rotated_circuit = circuit.copy()
    for qubit, axis in enumerate(basis):
        # Y eigenstates map to Z eigenstates by applying S-dagger before H.
        if axis == "Y":
            rotated_circuit.sdg(qubit)
        if axis in "XY":
            rotated_circuit.h(qubit)
    return rotated_circuit


def _validated_state(circuit: QuantumCircuit, basis: str) -> Statevector:
    state = Statevector.from_instruction(_rotate_for_measurement(circuit, basis))
    # Validate raw amplitudes before Qiskit's probability helpers can clip entries.
    raw_probabilities = np.abs(state.data) ** 2
    total_probability = float(np.sum(raw_probabilities))
    if (
        not np.all(np.isfinite(state.data))
        or not np.isfinite(total_probability)
        or abs(total_probability - 1.0) > PROBABILITY_TOLERANCE
    ):
        raise ValueError("Statevector amplitudes are not finite and normalized.")
    return Statevector(state.data / np.sqrt(total_probability), dims=state.dims())


def measurement_circuit(circuit: QuantumCircuit, basis: str) -> QuantumCircuit:
    """Copy a preparation and measure qubit i into bit i; basis labels are q0-first."""
    rotated_circuit = _rotate_for_measurement(circuit, basis)
    rotated_circuit.measure_all()
    return rotated_circuit


def ideal_state(circuit: QuantumCircuit) -> Statevector:
    """Validate a small unitary preparation once for repeated ideal measurements."""
    return _validated_state(circuit, "Z" * circuit.num_qubits)


def state_probabilities(state: Statevector, basis: str) -> dict[str, float]:
    """Rotate a validated pure state; axes are q0-first and outcomes q0-right."""
    num_qubits = state.num_qubits
    if num_qubits is None or not 1 <= num_qubits <= MAX_QUBITS:
        raise ValueError("Provide a 1–5 qubit statevector.")
    if (
        not isinstance(basis, str)
        or len(basis) != num_qubits
        or any(axis not in "XYZ" for axis in basis)
    ):
        raise ValueError("Supply one uppercase X, Y, or Z axis per qubit.")
    mass = float(np.sum(np.abs(state.data) ** 2))
    if not np.all(np.isfinite(state.data)) or abs(mass - 1) > PROBABILITY_TOLERANCE:
        raise ValueError("Statevector amplitudes are not finite and normalized.")
    rotations = QuantumCircuit(num_qubits)
    for qubit, axis in enumerate(basis):
        if axis == "Y":
            rotations.sdg(qubit)
        if axis in "XY":
            rotations.h(qubit)
    probabilities = np.abs(state.evolve(rotations).data) ** 2
    total = float(np.sum(probabilities))
    if not np.all(np.isfinite(probabilities)) or abs(total - 1) > PROBABILITY_TOLERANCE:
        raise ValueError("Rotated probabilities are not finite and normalized.")
    return {
        format(outcome, f"0{num_qubits}b"): float(probability / total)
        for outcome, probability in enumerate(probabilities)
    }


def ideal_probabilities(circuit: QuantumCircuit, basis: str) -> dict[str, float]:
    """Return ideal probabilities keyed by Qiskit strings q[n-1]...q0.

    Divide by the total mass only after validating normalization within 1e-12.
    This corrects statevector roundoff; no noise or sampling is included.
    """
    state = _validated_state(circuit, basis)
    probabilities = np.abs(state.data) ** 2
    total_probability = float(np.sum(probabilities))
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or abs(total_probability - 1.0) > PROBABILITY_TOLERANCE
    ):
        raise ValueError("Statevector probabilities are not finite and normalized.")

    return {
        format(outcome, f"0{circuit.num_qubits}b"): float(
            probability / total_probability
        )
        for outcome, probability in enumerate(probabilities)
    }


def sample_counts(
    circuit: QuantumCircuit, basis: str, shots: int, seed: int
) -> dict[str, int]:
    """Sample an ideal statevector locally; these are not hardware or noisy counts."""
    if isinstance(shots, bool) or not isinstance(shots, Integral) or shots <= 0:
        raise ValueError("shots must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    state = _validated_state(circuit, basis)
    state.seed(int(seed))
    counts = {
        str(outcome): int(count)
        for outcome, count in state.sample_counts(int(shots)).items()
    }
    if sum(counts.values()) != shots:
        raise RuntimeError("Sampled counts do not match the requested shots.")
    return counts
