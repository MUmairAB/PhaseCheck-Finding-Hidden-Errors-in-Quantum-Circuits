"""Analytic acceptance checks for state preparation and measurement conventions."""

from math import sqrt

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector

from phasecheck.circuits import bell_state
from phasecheck.execution import ideal_probabilities, measurement_circuit, sample_counts


CORRELATED = {"00": 0.5, "01": 0.0, "10": 0.0, "11": 0.5}
ANTICORRELATED = {"00": 0.0, "01": 0.5, "10": 0.5, "11": 0.0}
UNIFORM = {outcome: 0.25 for outcome in ("00", "01", "10", "11")}


@pytest.mark.parametrize(
    ("phase_flip", "basis", "expected_probabilities"),
    [
        (False, "ZZ", CORRELATED),
        (False, "XX", CORRELATED),
        (False, "YY", ANTICORRELATED),
        (False, "XY", UNIFORM),
        (True, "ZZ", CORRELATED),
        (True, "XX", ANTICORRELATED),
        (True, "YY", CORRELATED),
        (True, "XY", UNIFORM),
    ],
)
def test_bell_measurements_match_analytic_distributions(
    phase_flip, basis, expected_probabilities
):
    assert ideal_probabilities(bell_state(phase_flip), basis) == pytest.approx(
        expected_probabilities, abs=1e-12
    )


def test_xz_basis_starts_with_qubit_zero_but_count_strings_end_with_it():
    preparation = QuantumCircuit(2)
    preparation.h(0)
    preparation.x(1)

    assert ideal_probabilities(preparation, "XZ") == pytest.approx(
        {"00": 0.0, "01": 0.0, "10": 1.0, "11": 0.0}, abs=1e-12
    )


@pytest.mark.parametrize(
    ("positive_y", "expected_outcome"), [(True, "10"), (False, "11")]
)
def test_yz_distinguishes_positive_and_negative_i_on_qubit_zero(
    positive_y, expected_outcome
):
    preparation = QuantumCircuit(2)
    preparation.h(0)
    if positive_y:
        preparation.s(0)
    else:
        preparation.sdg(0)
    preparation.x(1)

    expected_probabilities = {
        outcome: float(outcome == expected_outcome)
        for outcome in ("00", "01", "10", "11")
    }
    assert ideal_probabilities(preparation, "YZ") == pytest.approx(
        expected_probabilities, abs=1e-12
    )


@pytest.mark.parametrize(
    ("positive_y", "expected_outcome"), [(True, "01"), (False, "11")]
)
def test_zy_distinguishes_positive_and_negative_i_on_qubit_one(
    positive_y, expected_outcome
):
    preparation = QuantumCircuit(2)
    preparation.x(0)
    preparation.h(1)
    if positive_y:
        preparation.s(1)
    else:
        preparation.sdg(1)

    expected_probabilities = {
        outcome: float(outcome == expected_outcome)
        for outcome in ("00", "01", "10", "11")
    }
    assert ideal_probabilities(preparation, "ZY") == pytest.approx(
        expected_probabilities, abs=1e-12
    )


def test_measurement_circuit_is_a_copy_with_terminal_qubit_to_same_bit_mapping():
    preparation = QuantumCircuit(2)
    preparation.h(0)
    preparation.s(0)
    preparation.x(1)
    preparation.global_phase = 0.37
    original_preparation = preparation.copy()

    measured_circuit = measurement_circuit(preparation, "YZ")

    assert preparation == original_preparation
    assert preparation.num_clbits == 0
    assert measured_circuit is not preparation
    assert measured_circuit.global_phase == preparation.global_phase
    assert measured_circuit.num_clbits == 2
    assert [
        instruction.operation.name for instruction in measured_circuit.data[-2:]
    ] == ["measure", "measure"]
    measurement_mapping = [
        (
            measured_circuit.find_bit(instruction.qubits[0]).index,
            measured_circuit.find_bit(instruction.clbits[0]).index,
        )
        for instruction in measured_circuit.data
        if instruction.operation.name == "measure"
    ]
    assert measurement_mapping == [(0, 0), (1, 1)]

    # Check the exported circuit's rotations independently of ideal_probabilities.
    rotated_preparation = measured_circuit.remove_final_measurements(inplace=False)
    actual_probabilities = Statevector.from_instruction(
        rotated_preparation
    ).probabilities()
    assert actual_probabilities == pytest.approx([0.0, 0.0, 1.0, 0.0], abs=1e-12)


@pytest.mark.parametrize(
    ("basis", "expected_probabilities"),
    [("ZZ", CORRELATED), ("XX", CORRELATED), ("YY", ANTICORRELATED), ("XY", UNIFORM)],
)
@pytest.mark.parametrize("control", ["global_phase", "cancelled_x"])
def test_equivalent_controls_preserve_bell_probabilities(
    control, basis, expected_probabilities
):
    preparation = bell_state()
    if control == "global_phase":
        preparation.global_phase = 0.37
    else:
        preparation.x(0)
        preparation.x(0)
    original_preparation = preparation.copy()

    assert ideal_probabilities(preparation, basis) == pytest.approx(
        expected_probabilities, abs=1e-12
    )
    assert preparation == original_preparation


def test_local_samples_repeat_with_a_seed_and_preserve_the_shot_budget():
    preparation = bell_state()
    original_preparation = preparation.copy()

    first_counts = sample_counts(preparation, "XY", shots=257, seed=4401)
    repeated_counts = sample_counts(preparation, "XY", shots=257, seed=4401)

    assert first_counts == repeated_counts
    assert sum(first_counts.values()) == 257
    assert set(first_counts) <= set(UNIFORM)
    assert all(isinstance(count, int) and count >= 0 for count in first_counts.values())
    assert preparation == original_preparation


def test_sampling_keeps_qiskit_bit_order_for_an_asymmetric_basis_state():
    preparation = QuantumCircuit(2)
    preparation.x(0)

    assert sample_counts(preparation, "ZZ", shots=17, seed=0) == {"01": 17}


@pytest.mark.parametrize("basis", ["", "Z", "ZZZ", "zz", "XA", None, 7, ["X", "Z"]])
def test_measurement_functions_reject_malformed_bases(basis):
    for operation in (ideal_probabilities, measurement_circuit):
        with pytest.raises(ValueError):
            operation(bell_state(), basis)
    with pytest.raises(ValueError):
        sample_counts(bell_state(), basis, shots=16, seed=0)


@pytest.mark.parametrize(
    "invalid_preparation", ["reset", "measured", "unbound", "empty", "too_large"]
)
def test_measurement_functions_reject_unsupported_preparations(invalid_preparation):
    preparation = QuantumCircuit(1)
    if invalid_preparation == "reset":
        preparation.reset(0)
    elif invalid_preparation == "measured":
        preparation.measure_all()
    elif invalid_preparation == "unbound":
        preparation.ry(Parameter("angle"), 0)
    elif invalid_preparation == "empty":
        preparation = QuantumCircuit(0)
    else:
        preparation = QuantumCircuit(6)
    basis = "Z" * preparation.num_qubits

    for operation in (ideal_probabilities, measurement_circuit):
        with pytest.raises(ValueError):
            operation(preparation, basis)
    with pytest.raises(ValueError):
        sample_counts(preparation, basis, shots=16, seed=0)


@pytest.mark.parametrize("prepare_superposition", [False, True])
def test_near_unitary_gate_cannot_hide_invalid_state_normalization(
    prepare_superposition,
):
    preparation = QuantumCircuit(1)
    if prepare_superposition:
        preparation.h(0)
    # Qiskit's default gate tolerance accepts this matrix; our 1e-12 contract must not.
    preparation.unitary([[sqrt(1 + 1e-10), 0], [0, 1]], [0])

    for operation in (ideal_probabilities, measurement_circuit):
        with pytest.raises(ValueError):
            operation(preparation, "Z")
    with pytest.raises(ValueError):
        sample_counts(preparation, "Z", shots=8, seed=0)


@pytest.mark.parametrize("shots", [0, -1, 1.5, True, None])
def test_sampling_rejects_invalid_shot_counts(shots):
    with pytest.raises(ValueError):
        sample_counts(bell_state(), "ZZ", shots=shots, seed=0)


@pytest.mark.parametrize("seed", [-1, 1.5, True, None])
def test_sampling_rejects_invalid_seeds(seed):
    with pytest.raises(ValueError):
        sample_counts(bell_state(), "ZZ", shots=16, seed=seed)
