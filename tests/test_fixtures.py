"""Independent checks for fixture partitioning and exact-state eligibility."""

from collections import Counter
import json

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from phasecheck.fixtures import Fixture, evaluate_fixture, generate_fixtures
from phasecheck.states import pure_state_trace_distance


def _circuit_signature(circuit):
    return (
        circuit.num_qubits,
        float(circuit.global_phase),
        tuple(
            (
                instruction.operation.name,
                tuple(circuit.find_bit(qubit).index for qubit in instruction.qubits),
                tuple(float(parameter) for parameter in instruction.operation.params),
            )
            for instruction in circuit.data
        ),
    )


@pytest.mark.parametrize("global_phase", [0.37, -1.2, np.pi])
def test_pure_state_distance_ignores_global_phase(global_phase):
    reference = np.array([1, 1j, -1, -1j], dtype=complex) / 2
    candidate = np.exp(1j * global_phase) * reference

    assert pure_state_trace_distance(
        Statevector(reference), candidate
    ) == pytest.approx(0, abs=1e-14)


@pytest.mark.parametrize(
    "angle", [0.5e-8, 0.999e-8, 1.001e-8, 2e-8, 1e-7, 0.2, np.pi / 2]
)
def test_trace_distance_preserves_tiny_genuine_differences(angle):
    reference = np.array([1.0, 0.0], dtype=complex)
    candidate = np.exp(0.37j) * np.array([np.cos(angle), np.sin(angle)])

    distance = pure_state_trace_distance(reference, candidate)

    assert distance == pytest.approx(abs(np.sin(angle)), rel=1e-7, abs=1e-16)
    assert distance > 0
    assert pure_state_trace_distance(candidate, reference) == pytest.approx(
        distance, rel=1e-7, abs=1e-16
    )


@pytest.mark.parametrize(
    "invalid_state",
    [[], [[1, 0]], [0, 0], [np.sqrt(1 + 1e-10), 0], [np.nan, 0], [np.inf, 0]],
)
def test_trace_distance_rejects_invalid_states(invalid_state):
    with pytest.raises(ValueError):
        pure_state_trace_distance(np.array([1.0, 0.0]), invalid_state)


def test_trace_distance_requires_matching_dimensions():
    with pytest.raises(ValueError):
        pure_state_trace_distance(np.array([1.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))


@pytest.mark.parametrize(
    ("split", "per_family"), [("development", 4), ("evaluation", 6)]
)
def test_generation_is_deterministic_balanced_and_interleaved(split, per_family):
    fixtures = generate_fixtures(split)
    repeated = generate_fixtures(split)

    assert len(fixtures) == 3 * per_family
    assert Counter(fixture.family for fixture in fixtures) == {
        "ghz": per_family,
        "graph": per_family,
        "uncompute": per_family,
    }
    assert [fixture.family for fixture in fixtures] == [
        "ghz",
        "graph",
        "uncompute",
    ] * per_family
    assert len({fixture.reference_id for fixture in fixtures}) == len(fixtures)
    assert {fixture.circuit.num_qubits for fixture in fixtures} == {2, 3, 4, 5}
    for fixture, second_fixture in zip(fixtures, repeated, strict=True):
        assert fixture.reference_id == second_fixture.reference_id
        assert fixture.circuit == second_fixture.circuit
        assert json.dumps(fixture.metadata, sort_keys=True) == json.dumps(
            second_fixture.metadata, sort_keys=True
        )
        assert fixture.circuit.num_clbits == 0
        assert fixture.circuit.num_parameters == 0
        assert len(fixture.metadata["operations"]) == len(fixture.circuit.data)


def test_splits_have_disjoint_rotation_values_and_no_complete_circuit_duplicates():
    development = generate_fixtures("development")
    evaluation = generate_fixtures("evaluation")
    development_angles = {
        value
        for fixture in development
        for value in fixture.metadata["angle_numerators_used"]
    }
    evaluation_angles = {
        value
        for fixture in evaluation
        for value in fixture.metadata["angle_numerators_used"]
    }

    assert development_angles.isdisjoint(evaluation_angles)
    assert {_circuit_signature(fixture.circuit) for fixture in development}.isdisjoint(
        {_circuit_signature(fixture.circuit) for fixture in evaluation}
    )


def test_invalid_split_is_rejected():
    with pytest.raises(ValueError):
        generate_fixtures("test")


def test_uncompute_references_restore_the_declared_ancilla():
    for split in ("development", "evaluation"):
        for fixture in generate_fixtures(split):
            if fixture.family != "uncompute":
                continue
            amplitudes = Statevector.from_instruction(fixture.circuit).data
            ancilla = fixture.metadata["ancilla"]
            excited_probability = sum(
                abs(amplitude) ** 2
                for outcome, amplitude in enumerate(amplitudes)
                if outcome & (1 << ancilla)
            )
            assert excited_probability == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize(
    ("angle", "expected_status", "needs_review"),
    [
        (1e-16, "excluded_input_equivalent", False),
        (0.5e-9, "excluded_input_equivalent", False),
        (2e-9, "excluded_input_equivalent", True),
        (0.5e-8, "excluded_input_equivalent", True),
        (0.999e-8, "excluded_input_equivalent", True),
        (1.001e-8, "selected", True),
        (2e-8, "selected", True),
        (2e-7, "selected", False),
    ],
)
def test_evaluator_uses_trace_distance_threshold_without_overlap_cancellation(
    angle, expected_status, needs_review
):
    circuit = QuantumCircuit(2)
    circuit.ry(angle, 0)
    fixture = Fixture("threshold-case", "ghz", circuit, {})

    candidate = evaluate_fixture(fixture)["candidates"][0]

    # Changing RY(theta) to RY(-theta) separates the output states by |sin(theta)|.
    assert candidate["fault_type"] == "phase_sign"
    assert candidate["trace_distance"] == pytest.approx(
        abs(np.sin(angle)), rel=1e-7, abs=1e-16
    )
    assert candidate["status"] == expected_status
    assert candidate["review_required"] is needs_review


def test_deleting_an_input_equivalent_gate_is_excluded():
    circuit = QuantumCircuit(2)
    circuit.x(1)
    circuit.z(0)
    result = evaluate_fixture(Fixture("input-equivalent", "ghz", circuit, {}))
    deleted_z = [
        candidate
        for candidate in result["candidates"]
        if candidate["fault_type"] == "gate_deletion"
        and candidate["gate_location"] == 1
    ]

    assert len(deleted_z) == 1
    assert deleted_z[0]["status"] == "excluded_input_equivalent"
    assert deleted_z[0]["trace_distance"] == pytest.approx(0, abs=1e-14)
    assert not deleted_z[0]["selected"]
    assert not deleted_z[0]["review_required"]


def test_omitting_uncompute_is_a_distinct_mutation_with_known_distance():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.rz(0.3, 1)
    circuit.cx(0, 1)
    fixture = Fixture(
        "uncompute-example", "uncompute", circuit, {"uncompute_gate_indices": [3]}
    )
    result = evaluate_fixture(fixture)
    deleted_compute, omitted_uncompute = (
        result["candidates"][1],
        result["candidates"][3],
    )

    assert deleted_compute["gate_location"] == 1
    assert omitted_uncompute["gate_location"] == 3
    assert omitted_uncompute["fault_type"] == "omitted_uncomputation"
    assert omitted_uncompute["trace_distance"] == pytest.approx(
        np.sqrt(3) / 2, abs=1e-12
    )


def test_evaluator_retains_every_catalog_decision_and_first_four_eligible_cases():
    for split in ("development", "evaluation"):
        for fixture in generate_fixtures(split):
            original_circuit = fixture.circuit.copy()
            original_metadata = json.dumps(fixture.metadata, sort_keys=True)
            result = evaluate_fixture(fixture)
            candidates = result["candidates"]
            controls = [case for case in result["cases"] if case["kind"] == "control"]
            faults = [case for case in result["cases"] if case["kind"] == "fault"]
            eligible = [
                candidate
                for candidate in candidates
                if candidate["status"] in ("selected", "eligible_not_selected")
            ]

            assert [candidate["candidate_id"] for candidate in candidates] == [
                f"m{index:02d}" for index in range(8)
            ]
            assert len(controls) == 2
            assert all(control["trace_distance"] <= 1e-8 for control in controls)
            assert [case["candidate_id"] for case in faults] == [
                candidate["candidate_id"] for candidate in eligible[:4]
            ]
            assert all(case["trace_distance"] > 1e-8 for case in faults)
            assert all(
                0 <= candidate["trace_distance"] <= 1
                for candidate in candidates
                if candidate["trace_distance"] is not None
            )
            assert fixture.circuit == original_circuit
            assert json.dumps(fixture.metadata, sort_keys=True) == original_metadata
            json.dumps(candidates, allow_nan=False)
            if fixture.family == "graph":
                assert candidates[2]["status"] == "inapplicable"
            if fixture.family != "uncompute":
                assert candidates[3]["status"] == "inapplicable"


def test_appended_phase_on_bell_state_changes_state_without_changing_z_distribution():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    candidate = evaluate_fixture(Fixture("bell", "ghz", circuit, {}))["candidates"][4]

    assert candidate["trace_distance"] == pytest.approx(1.0, abs=1e-12)
    assert candidate["z_total_variation"] == pytest.approx(0.0, abs=1e-12)
    assert candidate["z_invisible"] is True


@pytest.mark.parametrize(
    "invalid_preparation", ["measured", "reset", "one_qubit", "six_qubits"]
)
def test_evaluator_rejects_unsupported_reference_circuits(invalid_preparation):
    circuit = QuantumCircuit(2)
    if invalid_preparation == "measured":
        circuit.measure_all()
    elif invalid_preparation == "reset":
        circuit.reset(0)
    elif invalid_preparation == "one_qubit":
        circuit = QuantumCircuit(1)
    else:
        circuit = QuantumCircuit(6)
    with pytest.raises(ValueError):
        evaluate_fixture(Fixture("invalid", "ghz", circuit, {}))
