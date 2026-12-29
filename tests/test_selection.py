"""Independent checks of the selector objective and cached state measurements."""

from itertools import product

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from phasecheck.execution import ideal_probabilities, ideal_state, state_probabilities
from phasecheck.selection import (
    candidate_bases,
    fixed_schedule,
    greedy_schedule,
    random_schedule,
    select_measurements,
)


def test_cached_state_probabilities_match_direct_circuit_path():
    circuit = QuantumCircuit(3)
    circuit.ry(0.41, 0)
    circuit.h(1)
    circuit.s(1)
    circuit.x(2)
    circuit.cx(1, 0)
    state = ideal_state(circuit)
    for axes in product("XYZ", repeat=3):
        basis = "".join(axes)
        assert state_probabilities(state, basis) == pytest.approx(
            ideal_probabilities(circuit, basis), abs=1e-14
        )


def test_cached_state_rejects_invalid_amplitudes_and_axes():
    with pytest.raises(ValueError, match="normalized"):
        state_probabilities(Statevector([1.01, 0]), "Z")
    with pytest.raises(ValueError, match="axis"):
        state_probabilities(Statevector([1, 0]), "A")


@pytest.mark.parametrize("num_qubits", [2, 3, 4, 5])
def test_candidate_pool_is_bounded_and_seeded(num_qubits):
    bases = candidate_bases(num_qubits, 3301)
    assert len(bases) == min(64, 3**num_qubits)
    assert len(set(bases)) == len(bases)
    assert set(fixed_schedule(num_qubits)) <= set(bases)
    assert bases == candidate_bases(num_qubits, 3301)
    random = random_schedule(num_qubits, 42)
    assert len(set(random)) == 4
    assert random == random_schedule(num_qubits, 42)


def test_greedy_updates_best_separation_instead_of_rescoring_individual_bases():
    # XX's largest total wins first; complementary ZZ then beats redundant XY.
    bases = ["ZZ", "XX", "XY", "YY", "YZ"]
    separation = np.array(
        [[0, 0, 0.8], [0.9, 0.9, 0], [0.8, 0.8, 0], [0, 0, 0.1], [0, 0.1, 0.1]]
    )
    assert greedy_schedule(bases, separation) == ["XX", "ZZ", "XY", "YY"]


def test_exact_ties_are_lexicographic_not_input_order():
    assert greedy_schedule(["ZZ", "YY", "XZ", "XY", "XX"], np.ones((5, 2))) == [
        "XX",
        "XY",
        "XZ",
        "YY",
    ]


def test_selector_handles_no_state_changing_surrogates_with_recorded_fallback():
    result = select_measurements(QuantumCircuit(2), 3301)
    assert result["eligible_surrogates"] == 0
    assert result["schedule"] == fixed_schedule(2)
    assert result["fallback"] == "no_eligible_surrogates_fixed_schedule"


def test_selector_only_accepts_reference_and_reproduces_audit():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    original = circuit.copy()
    first = select_measurements(circuit, 9)
    second = select_measurements(circuit, 9)
    assert circuit == original
    assert len(first["surrogates"]) == 24
    assert len(set(first["schedule"])) == 4
    assert first["surrogates"] == second["surrogates"]
    assert first["separations"] == second["separations"]
    assert first["schedule"] == second["schedule"]
    assert "XX" in first["schedule"] or "YY" in first["schedule"]


def test_selector_timeout_is_a_failure_without_fixed_fallback():
    with pytest.raises(TimeoutError):
        select_measurements(QuantumCircuit(2), 1, timeout_seconds=0)
