"""Measurement contracts: analytic Bell expectations and q0-right bit order."""

import pytest
from qiskit import QuantumCircuit

from phasecheck.contract import measurement_contract, observable_label
from phasecheck.selection import fixed_schedule


def contract_by_observable(circuit, schedule):
    return {
        (entry["basis"], entry["observable"]): entry
        for entry in measurement_contract(circuit, schedule)
    }


def test_bell_contract_matches_analytic_expectations():
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    contract = contract_by_observable(bell, fixed_schedule(2))

    assert len(contract) == 4 * 3
    for key, expected, deterministic in [
        (("ZZ", "Z0 Z1"), 1.0, True),
        (("ZZ", "Z0"), 0.0, False),
        (("XX", "X0 X1"), 1.0, True),
        (("YY", "Y0 Y1"), -1.0, True),
        (("XY", "X0 Y1"), 0.0, False),
    ]:
        assert contract[key]["expected_expectation"] == pytest.approx(expected, abs=1e-12)
        assert contract[key]["deterministic"] is deterministic


def test_asymmetric_state_fixes_qubit_zero_as_the_rightmost_bit():
    one_on_qubit_zero = QuantumCircuit(2)
    one_on_qubit_zero.x(0)
    contract = contract_by_observable(one_on_qubit_zero, ["ZZ"])

    assert contract[("ZZ", "Z0")]["expected_expectation"] == pytest.approx(-1.0)
    assert contract[("ZZ", "Z1")]["expected_expectation"] == pytest.approx(1.0)
    assert contract[("ZZ", "Z0 Z1")]["expected_expectation"] == pytest.approx(-1.0)


def test_repeated_bases_are_listed_once_and_labels_are_q0_first():
    assert len(measurement_contract(QuantumCircuit(2), ["ZZ", "ZZ"])) == 3
    assert observable_label("XY", [0, 1]) == "X0 Y1"
    assert observable_label("XY", [1]) == "Y1"
    with pytest.raises(ValueError):
        measurement_contract(QuantumCircuit(2), [])
