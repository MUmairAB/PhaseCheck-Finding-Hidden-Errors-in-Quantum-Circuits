"""Deterministic acceptance checks for parity tests and multiple comparisons."""

import pytest

from phasecheck.statistics import MeasurementBatch, compare_measurements


BELL_REFERENCE = {
    "ZZ": {"00": 0.5, "11": 0.5},
    "XX": {"00": 0.5, "11": 0.5},
    "YY": {"01": 0.5, "10": 0.5},
    "XY": {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25},
}


def test_parity_subsets_use_qubit_zero_as_the_rightmost_count_bit():
    result = compare_measurements(
        {"XZ": {"00": 0.1, "01": 0.2, "10": 0.3, "11": 0.4}},
        [MeasurementBatch("XZ", {"00": 1, "01": 2, "10": 3, "11": 4})],
    )
    tests_by_qubits = {tuple(test["qubits"]): test for test in result["tests"]}

    assert set(tests_by_qubits) == {(0,), (1,), (0, 1)}
    for qubits, odd_count, odd_probability, expectation in [
        ((0,), 6, 0.6, -0.2),
        ((1,), 7, 0.7, -0.4),
        ((0, 1), 5, 0.5, 0.0),
    ]:
        test = tests_by_qubits[qubits]
        assert test["shots"] == 10
        assert test["odd_count"] == odd_count
        assert test["expected_odd_probability"] == pytest.approx(odd_probability)
        assert test["observed_expectation"] == pytest.approx(expectation)
        assert test["expected_expectation"] == pytest.approx(expectation)
        assert test["p_value"] == pytest.approx(1.0)
    assert not result["detected"]


def test_all_seven_nonempty_subsets_are_tested_for_three_qubits():
    result = compare_measurements(
        {"XYZ": {"101": 1.0}}, [MeasurementBatch("XYZ", {"101": 11})]
    )

    assert result["num_tests"] == 7
    assert [test["qubits"] for test in result["tests"]] == [
        [0],
        [1],
        [0, 1],
        [2],
        [0, 2],
        [1, 2],
        [0, 1, 2],
    ]
    assert [test["odd_count"] for test in result["tests"]] == [11, 0, 11, 11, 0, 11, 0]
    assert all(test["p_value"] == 1.0 for test in result["tests"])
    assert not result["detected"]


@pytest.mark.parametrize(
    ("expected_odd_probability", "counts", "expected_p_value", "detected"),
    [
        (0.5, {"0": 8}, 2 / 256, True),
        (0.5, {"0": 7, "1": 1}, 18 / 256, False),
        (0.5, {"0": 4, "1": 4}, 1.0, False),
        (0.25, {"0": 4}, 0.578125, False),
        (0.0, {"0": 8}, 1.0, False),
        (0.0, {"0": 7, "1": 1}, 0.0, True),
        (1.0, {"1": 8}, 1.0, False),
        (1.0, {"0": 1, "1": 7}, 0.0, True),
    ],
)
def test_exact_binomial_p_values_match_hand_calculated_cases(
    expected_odd_probability, counts, expected_p_value, detected
):
    result = compare_measurements(
        {"Z": {"0": 1 - expected_odd_probability, "1": expected_odd_probability}},
        [MeasurementBatch("Z", counts)],
    )

    assert result["num_tests"] == 1
    assert result["tests"][0]["p_value"] == pytest.approx(expected_p_value)
    assert result["tests"][0]["adjusted_p_value"] == pytest.approx(expected_p_value)
    assert result["detected"] is detected


def test_bonferroni_changes_a_nominally_significant_decision():
    reference = {"ZZ": {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25}}
    batches = [MeasurementBatch("ZZ", {"00": 3, "10": 3})]

    result = compare_measurements(reference, batches, alpha=0.05)
    qubit_zero_test = next(test for test in result["tests"] if test["qubits"] == [0])

    # Six identical fair-coin outcomes have two-sided probability 2 / 2**6.
    assert qubit_zero_test["p_value"] == pytest.approx(1 / 32)
    assert qubit_zero_test["adjusted_p_value"] == pytest.approx(3 / 32)
    assert result["per_test_alpha"] == pytest.approx(0.05 / 3)
    assert not result["detected"]
    assert not qubit_zero_test["rejected"]
    assert compare_measurements(reference, batches, alpha=3 / 32)["detected"]


def test_repeated_bases_pool_shots_before_counting_three_or_twelve_tests():
    repeated_z_batches = [
        MeasurementBatch("ZZ", {"00": 512, "11": 512}) for _ in range(4)
    ]
    fixed_pauli_batches = [
        MeasurementBatch("ZZ", {"00": 512, "11": 512}),
        MeasurementBatch("XX", {"00": 512, "11": 512}),
        MeasurementBatch("YY", {"01": 512, "10": 512}),
        MeasurementBatch("XY", {"00": 256, "01": 256, "10": 256, "11": 256}),
    ]

    pooled_result = compare_measurements(
        {"ZZ": BELL_REFERENCE["ZZ"]}, repeated_z_batches
    )
    fixed_result = compare_measurements(BELL_REFERENCE, fixed_pauli_batches)

    assert pooled_result["num_tests"] == 3
    assert fixed_result["num_tests"] == 12
    assert pooled_result["per_test_alpha"] == pytest.approx(0.05 / 3)
    assert fixed_result["per_test_alpha"] == pytest.approx(0.05 / 12)
    assert all(test["shots"] == 4096 for test in pooled_result["tests"])
    assert all(test["shots"] == 1024 for test in fixed_result["tests"])
    assert not pooled_result["detected"]
    assert not fixed_result["detected"]


def test_pooling_weights_batches_by_their_shots():
    result = compare_measurements(
        {"Z": {"0": 0.25, "1": 0.75}},
        [MeasurementBatch("Z", {"0": 1}), MeasurementBatch("Z", {"1": 3})],
    )

    assert result["num_tests"] == 1
    assert result["tests"][0]["shots"] == 4
    assert result["tests"][0]["odd_count"] == 3
    assert result["tests"][0]["observed_expectation"] == -0.5
    assert not result["detected"]


def test_balanced_phi_minus_histograms_expose_phase_only_in_xx_and_yy():
    phase_flipped_batches = [
        MeasurementBatch("ZZ", {"00": 512, "11": 512}),
        MeasurementBatch("XX", {"01": 512, "10": 512}),
        MeasurementBatch("YY", {"00": 512, "11": 512}),
        MeasurementBatch("XY", {"00": 256, "01": 256, "10": 256, "11": 256}),
    ]

    fixed_result = compare_measurements(BELL_REFERENCE, phase_flipped_batches)
    z_only_result = compare_measurements(
        {"ZZ": BELL_REFERENCE["ZZ"]}, [phase_flipped_batches[0]] * 4
    )

    rejected_tests = {
        (test["basis"], tuple(test["qubits"]))
        for test in fixed_result["tests"]
        if test["rejected"]
    }
    assert rejected_tests == {("XX", (0, 1)), ("YY", (0, 1))}
    assert fixed_result["detected"]
    assert not z_only_result["detected"]


@pytest.mark.parametrize("basis", ["", "A", "Zz", "ZZZZZZ", None, 7, ["Z"]])
def test_malformed_measurement_bases_raise_value_error(basis):
    with pytest.raises(ValueError):
        compare_measurements({"Z": {"0": 1.0}}, [MeasurementBatch(basis, {"0": 1})])


def test_measurement_batches_must_have_consistent_width():
    with pytest.raises(ValueError):
        compare_measurements(
            {"Z": {"0": 1.0}, "ZZ": {"00": 1.0}},
            [MeasurementBatch("Z", {"0": 1}), MeasurementBatch("ZZ", {"00": 1})],
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        {},
        {"0": 0.8},
        {"0": 0.6, "1": 0.5},
        {"0": -0.1, "1": 1.1},
        {"0": float("nan")},
        {"0": float("inf")},
        {"0": True},
        {"0": "1"},
        {"00": 1.0},
        {"2": 1.0},
        {0: 1.0},
    ],
)
def test_malformed_reference_distributions_raise_value_error(probabilities):
    with pytest.raises(ValueError):
        compare_measurements({"Z": probabilities}, [MeasurementBatch("Z", {"0": 8})])


@pytest.mark.parametrize(
    "counts",
    [
        {},
        {"0": 0},
        {"0": -1},
        {"0": 1.5},
        {"0": True},
        {"0": "8"},
        {"0": float("nan")},
        {"00": 8},
        {"2": 8},
        {0: 8},
    ],
)
def test_malformed_counts_raise_value_error(counts):
    with pytest.raises(ValueError):
        compare_measurements({"Z": {"0": 1.0}}, [MeasurementBatch("Z", counts)])


@pytest.mark.parametrize(
    "alpha", [0, 1, -0.1, 1.1, float("nan"), float("inf"), True, "0.05", None]
)
def test_malformed_alpha_raises_value_error(alpha):
    with pytest.raises(ValueError):
        compare_measurements(
            {"Z": {"0": 1.0}}, [MeasurementBatch("Z", {"0": 8})], alpha=alpha
        )


@pytest.mark.parametrize(
    "reference", [{}, {"X": {"0": 1.0}}, {"Z": {"0": 1.0}, "X": {"0": 1.0}}]
)
def test_reference_bases_must_match_measured_bases_exactly(reference):
    with pytest.raises(ValueError):
        compare_measurements(reference, [MeasurementBatch("Z", {"0": 8})])


def test_empty_batch_sequence_raises_value_error():
    with pytest.raises(ValueError):
        compare_measurements({}, [])
