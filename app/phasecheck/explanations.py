"""Plain-language explanations of parity tests from compare_measurements results.

Each explanation names the observable, its exact reference expectation, the observed
counts and expectation, and the existing p-values. The Clopper-Pearson interval is
descriptive: it uses the Bonferroni-adjusted level for comparability, but the decision
remains the existing two-sided binomial test. Explanations name a violated
expectation; they never locate the faulty gate.
"""

from math import isfinite
from numbers import Integral, Real

from scipy.stats import binomtest

from phasecheck.contract import DETERMINISTIC_TOLERANCE, observable_label

# Recorded expectations must equal 1 - 2 * odd fraction within roundoff.
EXPECTATION_TOLERANCE = 1e-12


def _probability(value, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite number in [0, 1].")
    return float(value)


def _validated_test(test) -> dict:
    """Reject result rows that are malformed or internally inconsistent."""
    if not isinstance(test, dict):
        raise ValueError("Each parity test must be a dictionary.")
    basis, qubits = test.get("basis"), test.get("qubits")
    if (
        not isinstance(basis, str)
        or not basis
        or any(axis not in "XYZ" for axis in basis)
    ):
        raise ValueError("Each parity test needs an X, Y, Z basis label.")
    if (
        not isinstance(qubits, list)
        or not qubits
        or any(isinstance(q, bool) or not isinstance(q, int) for q in qubits)
        or qubits != sorted(set(qubits))
        or qubits[0] < 0
        or qubits[-1] >= len(basis)
    ):
        raise ValueError("Parity qubits must be sorted, distinct indices of the basis.")
    shots, odd_count = test.get("shots"), test.get("odd_count")
    if isinstance(shots, bool) or not isinstance(shots, Integral) or shots <= 0:
        raise ValueError("Shots must be a positive integer.")
    if (
        isinstance(odd_count, bool)
        or not isinstance(odd_count, Integral)
        or not 0 <= odd_count <= shots
    ):
        raise ValueError("The odd-outcome count must lie between zero and the shots.")
    expected_odd = _probability(
        test.get("expected_odd_probability"), "The expected odd probability"
    )
    _probability(test.get("p_value"), "The p-value")
    _probability(test.get("adjusted_p_value"), "The adjusted p-value")
    if not isinstance(test.get("rejected"), bool):
        raise ValueError("Each parity test needs a boolean rejection flag.")
    for field, recomputed in [
        ("observed_expectation", 1 - 2 * odd_count / shots),
        ("expected_expectation", 1 - 2 * expected_odd),
    ]:
        value = test.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not isfinite(value)
            or abs(value - recomputed) > EXPECTATION_TOLERANCE
        ):
            raise ValueError(f"{field} is inconsistent with the recorded counts.")
    return test


def expectation_interval(odd_count: int, shots: int, confidence: float) -> list[float]:
    """Clopper-Pearson interval for the parity expectation, 1 - 2 x odd fraction."""
    proportion = binomtest(int(odd_count), int(shots)).proportion_ci(
        confidence_level=confidence, method="exact"
    )
    return [1 - 2 * proportion.high, 1 - 2 * proportion.low]


def _format_p(value: float, impossible: bool, numerically_deterministic: bool) -> str:
    if value != 0:
        return f"{value:.3g}"
    # An interior binomial probability can underflow to zero without being impossible.
    if impossible:
        return "0 (impossible under the recorded reference)"
    if numerically_deterministic:
        return (
            "0 (below floating-point resolution; numerically deterministic reference)"
        )
    return "0 (below floating-point resolution)"


def explain_test(test: dict, per_test_alpha: float) -> str:
    """One concise sentence block for a single parity test."""
    test = _validated_test(test)
    per_test_alpha = _probability(per_test_alpha, "The per-test alpha")
    if not 0 < per_test_alpha < 1:
        raise ValueError("The per-test alpha must lie strictly between zero and one.")
    if test["rejected"] != (test["p_value"] <= per_test_alpha):
        raise ValueError("The rejection flag disagrees with the recorded p-value.")
    confidence = 1 - per_test_alpha
    low, high = expectation_interval(test["odd_count"], test["shots"], confidence)
    observable = observable_label(test["basis"], test["qubits"])
    # A numerical tolerance labels the expectation; it does not make a positive mass zero.
    expected_odd = test["expected_odd_probability"]
    numerically_deterministic = (
        abs(abs(test["expected_expectation"]) - 1) <= DETERMINISTIC_TOLERANCE
    )
    impossible = (expected_odd == 0 and test["odd_count"] > 0) or (
        expected_odd == 1 and test["odd_count"] < test["shots"]
    )
    conclusion = (
        "This test rejects the reference expectation at the declared significance level. "
        "It does not identify a faulty gate."
        if test["rejected"]
        else "This parity test detected no discrepancy at the declared significance level."
    )
    return (
        f"<{observable}> measured in basis {test['basis']}: reference expectation "
        f"{test['expected_expectation']:+.3f}, observed "
        f"{test['observed_expectation']:+.3f} from {test['shots']} shots "
        f"({test['odd_count']} odd-parity outcomes). "
        f"p = {_format_p(test['p_value'], impossible, numerically_deterministic)}, Bonferroni-adjusted p = "
        f"{_format_p(test['adjusted_p_value'], impossible, numerically_deterministic)}. Descriptive {100 * confidence:.2f}% "
        "Clopper-Pearson interval for the observed expectation: "
        f"[{low:+.3f}, {high:+.3f}]. "
        f"{conclusion}"
    )


def explain_comparison(comparison: dict) -> list[str]:
    """Explanations for rejected tests, or the bounded meaning of a pass."""
    if not isinstance(comparison, dict) or not isinstance(
        comparison.get("tests"), list
    ):
        raise ValueError("Supply a compare_measurements result with its tests.")
    num_tests = comparison.get("num_tests")
    per_test_alpha = _probability(
        comparison.get("per_test_alpha"), "The per-test alpha"
    )
    if isinstance(num_tests, bool) or not isinstance(num_tests, Integral):
        raise ValueError("The comparison needs an integer test count.")
    if num_tests <= 0 or num_tests != len(comparison["tests"]):
        raise ValueError("The comparison's test count does not match its tests.")
    alpha = _probability(comparison.get("alpha"), "The overall alpha")
    if (
        not 0 < alpha < 1
        or not 0 < per_test_alpha < 1
        or per_test_alpha != alpha / num_tests
    ):
        raise ValueError("The per-test alpha disagrees with the Bonferroni plan.")
    tests = [_validated_test(test) for test in comparison["tests"]]
    for test in tests:
        if test["rejected"] != (test["p_value"] <= per_test_alpha):
            raise ValueError("The rejection flag disagrees with the recorded p-value.")
        if test["adjusted_p_value"] != min(1.0, test["p_value"] * num_tests):
            raise ValueError("The adjusted p-value disagrees with the Bonferroni plan.")
    rejected = [test for test in tests if test["rejected"]]
    if (
        not isinstance(comparison.get("detected"), bool)
        or bool(rejected) != comparison["detected"]
    ):
        raise ValueError("The detection flag disagrees with the rejected tests.")
    if not rejected:
        return [
            f"No discrepancy detected at this budget: {num_tests} parity tests at "
            f"per-test alpha {per_test_alpha:.3g}. This is not a proof that the "
            "circuits are equivalent."
        ]
    return [explain_test(test, per_test_alpha) for test in rejected]
