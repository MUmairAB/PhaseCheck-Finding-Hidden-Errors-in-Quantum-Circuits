"""The parity observables a measurement schedule tests, with their reference expectations."""

from math import fsum

from qiskit import QuantumCircuit

from phasecheck.execution import ideal_state, state_probabilities

DETERMINISTIC_TOLERANCE = 1e-12


def observable_label(basis: str, qubits: list[int]) -> str:
    """Pauli factors in q0-first order, e.g. basis "XY" on qubits [0, 1] is "X0 Y1"."""
    return " ".join(f"{basis[qubit]}{qubit}" for qubit in qubits)


def measurement_contract(reference: QuantumCircuit, schedule: list[str]) -> list[dict]:
    """List every nonempty parity tested by the schedule's distinct bases.

    The expectation is that of the product of the measured Pauli axes on the subset,
    computed from exact reference probabilities; outcome bit q is qubit q.
    """
    if not schedule:
        raise ValueError("Supply at least one measurement basis.")
    state = ideal_state(reference)
    num_qubits = reference.num_qubits
    entries = []
    for basis in dict.fromkeys(schedule):
        probabilities = state_probabilities(state, basis)
        for subset_mask in range(1, 2**num_qubits):
            qubits = [qubit for qubit in range(num_qubits) if subset_mask >> qubit & 1]
            odd_probability = fsum(
                probability
                for outcome, probability in probabilities.items()
                if (int(outcome, 2) & subset_mask).bit_count() % 2
            )
            expectation = 1 - 2 * odd_probability
            entries.append(
                {
                    "basis": basis,
                    "qubits": qubits,
                    "observable": observable_label(basis, qubits),
                    "expected_expectation": expectation,
                    # Numerically deterministic within the declared tolerance.
                    "deterministic": abs(abs(expectation) - 1)
                    <= DETERMINISTIC_TOLERANCE,
                }
            )
    return entries
