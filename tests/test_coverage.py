"""Coverage map: Bell visibility, the pilot's blind graph-state fault, and equivalence."""

import pytest
from qiskit import QuantumCircuit

from phasecheck.coverage import coverage_map, single_edit_mutants
from phasecheck.fixtures import evaluate_fixture, generate_fixtures
from phasecheck.selection import fixed_schedule


def rows_by_id(result):
    return {row["mutant_id"]: row for row in result["mutants"]}


def test_bell_phase_flip_is_visible_only_through_xx_and_yy():
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    rows = rows_by_id(coverage_map(bell, fixed_schedule(2)))

    # A Z after the CX turns Φ+ into Φ−: Z histograms match, XX and YY flip.
    phase_flip = rows["insert_z@1:q0"]
    assert phase_flip["status"] == "visible"
    assert set(phase_flip["revealing_bases"]) == {"XX", "YY"}
    assert phase_flip["trace_distance"] == pytest.approx(1.0, abs=1e-12)
    assert {row["status"] for row in rows.values()} == {"visible"}


def test_reproduces_the_pilot_mixed_axis_blind_fault():
    fixture = next(
        item
        for item in generate_fixtures("evaluation")
        if item.reference_id == "evaluation-graph-00"
    )
    pilot_fault = evaluate_fixture(fixture)["candidates"][0]
    assert pilot_fault["candidate_id"] == "m00" and pilot_fault["status"] == "selected"

    rows = rows_by_id(coverage_map(fixture.circuit, fixed_schedule(2)))
    blind = rows[f"negate_angle@{pilot_fault['gate_location']}"]

    # The held-out pilot found this fault visible only in YZ, ZX, and ZY (q0-first axes).
    assert blind["status"] == "blind"
    assert set(blind["revealing_bases"]) == {"YZ", "ZX", "ZY"}
    assert blind["trace_distance"] == pytest.approx(
        pilot_fault["trace_distance"], abs=1e-12
    )


def test_input_equivalent_edits_are_excluded_rather_than_reported_blind():
    circuit = QuantumCircuit(2)
    circuit.x(1)
    circuit.z(0)
    rows = rows_by_id(coverage_map(circuit, fixed_schedule(2)))

    # Z acting on |0> leaves the state unchanged; Z on |1> changes only a global phase.
    assert rows["delete@1"]["status"] == "input_equivalent"
    assert rows["insert_z@0:q1"]["status"] == "input_equivalent"
    assert rows["delete@0"]["status"] == "visible"


def test_every_state_changing_mutant_is_revealed_by_some_local_basis():
    references = [
        item
        for item in generate_fixtures("development")
        if item.circuit.num_qubits <= 3
    ]
    for fixture in references[:4]:
        result = coverage_map(
            fixture.circuit, fixed_schedule(fixture.circuit.num_qubits)
        )
        for row in result["mutants"]:
            # Local Pauli bases are tomographically complete for pure states.
            assert (row["status"] == "input_equivalent") == (not row["revealing_bases"])
        assert sum(result["counts"].values()) == len(result["mutants"])


def test_enumeration_is_deterministic_and_leaves_the_reference_unchanged():
    reference = QuantumCircuit(2)
    reference.ry(0.4, 0)
    reference.cx(0, 1)
    original = reference.copy()
    first = [mutant["mutant_id"] for mutant in single_edit_mutants(reference)]

    assert first == [mutant["mutant_id"] for mutant in single_edit_mutants(reference)]
    assert first == [
        "delete@0", "negate_angle@0", "insert_z@0:q0",
        "delete@1", "reverse_cx@1", "insert_z@1:q0", "insert_z@1:q1",
    ]  # fmt: skip
    assert reference == original
    with pytest.raises(ValueError):
        coverage_map(reference, ["ZZZ"])


@pytest.mark.parametrize("schedule", [["AA"], ["zx"], [None], []])
def test_invalid_schedule_is_rejected_even_with_no_mutants(schedule):
    with pytest.raises(ValueError, match="axis"):
        coverage_map(QuantumCircuit(2), schedule, mutants=[])


def test_qubit_limit_is_checked_before_enumerating_bases(monkeypatch):
    def unexpected_enumeration(*args, **kwargs):
        raise AssertionError("Basis enumeration must not run for unsupported widths.")

    monkeypatch.setattr("phasecheck.coverage.product", unexpected_enumeration)
    with pytest.raises(ValueError):
        coverage_map(QuantumCircuit(6), ["ZZZZZZ"], mutants=[])
