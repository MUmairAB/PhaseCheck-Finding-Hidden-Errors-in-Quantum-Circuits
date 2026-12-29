"""Explanations: named observables, honest intervals, and malformed-result rejection."""

import pytest
from scipy.stats import binomtest

from phasecheck.circuits import bell_state
from phasecheck.contract import measurement_contract
from phasecheck.execution import ideal_probabilities
from phasecheck.explanations import explain_comparison, expectation_interval
from phasecheck.statistics import MeasurementBatch, compare_measurements

BELL_REFERENCE = {
    "ZZ": {"00": 0.5, "01": 0.0, "10": 0.0, "11": 0.5},
    "XX": {"00": 0.5, "01": 0.0, "10": 0.0, "11": 0.5},
    "YY": {"00": 0.0, "01": 0.5, "10": 0.5, "11": 0.0},
    "XY": {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25},
}


def comparison_for(xx_counts, yy_counts):
    return compare_measurements(
        BELL_REFERENCE,
        [
            MeasurementBatch("ZZ", {"00": 512, "11": 512}),
            MeasurementBatch("XX", xx_counts),
            MeasurementBatch("YY", yy_counts),
            MeasurementBatch("XY", {"00": 256, "01": 256, "10": 256, "11": 256}),
        ],
    )


def phase_flip_comparison():
    # Φ− flips the XX and YY parities while matching ZZ.
    return comparison_for({"01": 512, "10": 512}, {"00": 512, "11": 512})


def test_rejected_parities_name_the_observable_counts_and_interval():
    lines = explain_comparison(phase_flip_comparison())

    assert len(lines) == 2
    assert lines[0].startswith("<X0 X1> measured in basis XX")
    assert "reference expectation +1.000, observed -1.000 from 1024 shots" in lines[0]
    assert "(1024 odd-parity outcomes)" in lines[0]
    assert "p = 0 (impossible under the recorded reference)" in lines[0]
    # The interval level matches the per-test Bonferroni level, 1 - 0.05 / 12.
    assert "Descriptive 99.58% Clopper-Pearson interval" in lines[0]
    assert lines[1].startswith("<Y0 Y1> measured in basis YY")
    assert all("does not identify a faulty gate" in line for line in lines)


def test_interval_maps_the_clopper_pearson_odd_fraction_to_an_expectation():
    low, high = expectation_interval(odd_count=30, shots=100, confidence=0.99)
    proportion = binomtest(30, 100).proportion_ci(confidence_level=0.99, method="exact")

    # Expectation = 1 - 2 x odd fraction, so the bounds swap order.
    assert (low, high) == pytest.approx(
        (1 - 2 * proportion.high, 1 - 2 * proportion.low)
    )
    assert low < 1 - 2 * 0.30 < high


def test_a_pass_is_described_only_as_no_discrepancy_at_this_budget():
    lines = explain_comparison(
        comparison_for({"00": 512, "11": 512}, {"01": 512, "10": 512})
    )

    assert lines == [
        "No discrepancy detected at this budget: 12 parity tests at per-test alpha "
        "0.00417. This is not a proof that the circuits are equivalent."
    ]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda test: test.update(odd_count=2000),
        lambda test: test.update(qubits=[2]),
        lambda test: test.update(qubits=[1, 0]),
        lambda test: test.update(observed_expectation=0.5),
        lambda test: test.update(observed_expectation=float("nan")),
        lambda test: test.update(expected_expectation=float("nan")),
        lambda test: test.update(p_value=1.5),
        lambda test: test.update(shots=0),
        lambda test: test.pop("rejected"),
        lambda test: test.update(basis="XQ"),
    ],
)
def test_malformed_or_inconsistent_result_rows_are_rejected(corrupt):
    comparison = phase_flip_comparison()
    corrupt(comparison["tests"][0])

    with pytest.raises(ValueError):
        explain_comparison(comparison)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda comparison: comparison.update(detected=False),
        lambda comparison: comparison.update(num_tests=11),
        lambda comparison: comparison.update(per_test_alpha=None),
        lambda comparison: comparison.update(tests=None),
        lambda comparison: comparison.update(per_test_alpha=0),
        lambda comparison: comparison.update(per_test_alpha=0.1),
        lambda comparison: comparison.update(detected=1),
    ],
)
def test_summary_fields_must_agree_with_the_tests(corrupt):
    comparison = phase_flip_comparison()
    corrupt(comparison)

    with pytest.raises(ValueError):
        explain_comparison(comparison)


def test_underflow_is_not_described_as_an_impossible_outcome():
    comparison = compare_measurements(
        {"Z": {"0": 0.5, "1": 0.5}}, [MeasurementBatch("Z", {"0": 2000})]
    )
    # The true two-sided p-value is 2**-1999, positive but smaller than a float.
    assert comparison["tests"][0]["p_value"] == 0
    explanation = explain_comparison(comparison)[0]

    assert "below floating-point resolution" in explanation
    assert "impossible" not in explanation
    assert "at the declared significance level" in explanation


def test_statevector_roundoff_zero_is_labelled_like_the_contract_table():
    schedule = ["ZZ", "XX", "YY", "XY"]
    # Exact statevector probabilities, not literal zeros: forbidden outcomes keep
    # roundoff.
    reference = {basis: ideal_probabilities(bell_state(), basis) for basis in schedule}
    comparison = compare_measurements(
        reference,
        [
            MeasurementBatch("ZZ", {"00": 512, "11": 512}),
            MeasurementBatch("XX", {"01": 512, "10": 512}),
            MeasurementBatch("YY", {"00": 512, "11": 512}),
            MeasurementBatch("XY", {"00": 256, "01": 256, "10": 256, "11": 256}),
        ],
    )
    deterministic = {
        entry["observable"]
        for entry in measurement_contract(bell_state(), schedule)
        if entry["deterministic"]
    }
    lines = explain_comparison(comparison)

    assert {"X0 X1", "Y0 Y1"} <= deterministic
    assert len(lines) == 2
    assert "numerically deterministic reference" in lines[0]
    assert "impossible" not in lines[0]
    assert "impossible under the recorded reference" in lines[1]


def test_positive_reference_mass_is_not_relabelled_as_impossible():
    comparison = compare_measurements(
        {"ZZ": {"00": 0.5, "01": 5e-16, "10": 5e-16, "11": 0.5 - 1e-15}},
        [MeasurementBatch("ZZ", {"01": 1024})],
    )
    # Odd Z0 Z1 parity has reference mass 1e-15, inside the 1e-12 tolerance.
    parity_line = next(
        line for line in explain_comparison(comparison) if line.startswith("<Z0 Z1>")
    )

    assert "numerically deterministic reference" in parity_line
    assert "floating-point resolution" in parity_line
    assert "impossible" not in parity_line


def test_empty_comparison_cannot_be_described_as_a_pass():
    with pytest.raises(ValueError):
        explain_comparison(
            {
                "tests": [],
                "num_tests": 0,
                "per_test_alpha": 0.05,
                "alpha": 0.05,
                "detected": False,
            }
        )


@pytest.mark.parametrize(
    "field,value", [("rejected", False), ("adjusted_p_value", 0.1)]
)
def test_test_decisions_must_agree_with_the_recorded_p_values(field, value):
    comparison = phase_flip_comparison()
    rejected = next(test for test in comparison["tests"] if test["rejected"])
    rejected[field] = value
    comparison["detected"] = any(test["rejected"] for test in comparison["tests"])

    with pytest.raises(ValueError):
        explain_comparison(comparison)
