"""Analytic state preparations used by the first PhaseCheck diagnostic."""

from qiskit import QuantumCircuit


def bell_state(phase_flip: bool = False) -> QuantumCircuit:
    """Prepare (|00> + |11>)/sqrt(2), optionally flipping its relative phase."""
    circuit = QuantumCircuit(2, name="bell_minus" if phase_flip else "bell_plus")
    circuit.h(0)
    circuit.cx(0, 1)
    if phase_flip:
        circuit.z(0)
    return circuit
