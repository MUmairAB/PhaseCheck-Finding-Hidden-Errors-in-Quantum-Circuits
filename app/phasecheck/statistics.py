"""Compare sampled parity outcomes with an ideal reference contract."""

from collections import Counter
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Integral, Real
from typing import Mapping, Sequence

from scipy.stats import binomtest

PROBABILITY_TOLERANCE = 1e-12


@dataclass
class MeasurementBatch:
    """One execution's counts; basis labels are q0-first, bitstrings are q0-right."""

    basis: str
    counts: Mapping[str, int]


def _validate_outcomes(values: Mapping[str, Real], num_qubits: int) -> None:
    if not values:
        raise ValueError("Outcome data must not be empty.")
    for outcome in values:
        if (
            not isinstance(outcome, str)
            or len(outcome) != num_qubits
            or any(bit not in "01" for bit in outcome)
        ):
            raise ValueError("Outcomes must be binary strings with one bit per qubit.")


def _normalize_reference(
    probabilities: Mapping[str, float], num_qubits: int
) -> dict[str, float]:
    _validate_outcomes(probabilities, num_qubits)
    for probability in probabilities.values():
        if (
            isinstance(probability, bool)
            or not isinstance(probability, Real)
            or not isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError(
                "Reference probabilities must be finite numbers in [0, 1]."
            )
    total_probability = fsum(probabilities.values())
    if abs(total_probability - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError("Reference probabilities must sum to one within 1e-12.")
    return {
        outcome: float(value / total_probability)
        for outcome, value in probabilities.items()
    }


def compare_measurements(
    reference_probabilities: Mapping[str, Mapping[str, float]],
    batches: Sequence[MeasurementBatch],
    alpha: float = 0.05,
) -> dict:
    """Test all nonempty parity subsets, pooling repeated bases before Bonferroni.

    The reference must be ideal probabilities, not estimated counts. Small mass
    roundoff (at most 1e-12) is normalized explicitly; larger errors fail.
    """
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, Real)
        or not isfinite(alpha)
        or not 0 < alpha < 1
    ):
        raise ValueError("alpha must be a finite number strictly between zero and one.")
    if not batches:
        raise ValueError("At least one measurement batch is required.")
    if not isinstance(batches[0].basis, str):
        raise ValueError("Each basis must be a string of uppercase X, Y, or Z axes.")

    pooled_counts = {}
    num_qubits = len(batches[0].basis)
    if not 1 <= num_qubits <= 5:
        raise ValueError("Parity diagnostics support 1–5 qubits.")
    for batch in batches:
        if (
            not isinstance(batch.basis, str)
            or len(batch.basis) != num_qubits
            or any(axis not in "XYZ" for axis in batch.basis)
        ):
            raise ValueError(
                "Each basis must contain one uppercase X, Y, or Z per qubit."
            )
        _validate_outcomes(batch.counts, num_qubits)
        if any(
            isinstance(count, bool) or not isinstance(count, Integral) or count < 0
            for count in batch.counts.values()
        ):
            raise ValueError("Counts must be nonnegative integers.")
        if sum(batch.counts.values()) <= 0:
            raise ValueError("Each batch must contain at least one shot.")
        pooled_counts.setdefault(batch.basis, Counter()).update(batch.counts)

    if set(reference_probabilities) != set(pooled_counts):
        raise ValueError("Reference bases must exactly match the measured bases.")
    normalized_reference = {
        basis: _normalize_reference(probabilities, num_qubits)
        for basis, probabilities in reference_probabilities.items()
    }
    num_tests = len(pooled_counts) * (2**num_qubits - 1)
    per_test_alpha = float(alpha / num_tests)
    tests = []

    for basis, counts in pooled_counts.items():
        shots = sum(counts.values())
        for subset_mask in range(1, 2**num_qubits):
            qubits = [
                qubit for qubit in range(num_qubits) if subset_mask & (1 << qubit)
            ]
            # Integer masks preserve Qiskit's convention that qubit 0 is the rightmost bit.
            odd_count = sum(
                count
                for outcome, count in counts.items()
                if (int(outcome, 2) & subset_mask).bit_count() % 2
            )
            odd_probability = fsum(
                probability
                for outcome, probability in normalized_reference[basis].items()
                if (int(outcome, 2) & subset_mask).bit_count() % 2
            )
            # fsum can exceed a probability boundary only by floating-point roundoff.
            if odd_probability > 1 and odd_probability <= 1 + PROBABILITY_TOLERANCE:
                odd_probability = 1.0
            p_value = float(
                binomtest(
                    odd_count, shots, odd_probability, alternative="two-sided"
                ).pvalue
            )
            tests.append(
                {
                    "basis": basis,
                    "qubits": qubits,
                    "shots": int(shots),
                    "odd_count": int(odd_count),
                    "expected_odd_probability": odd_probability,
                    "observed_expectation": 1 - 2 * odd_count / shots,
                    "expected_expectation": 1 - 2 * odd_probability,
                    "p_value": p_value,
                    "adjusted_p_value": min(1.0, p_value * num_tests),
                    "rejected": p_value <= per_test_alpha,
                }
            )

    detected = any(test["rejected"] for test in tests)
    return {
        "detected": detected,
        "verdict": (
            "discrepancy detected"
            if detected
            else "no discrepancy detected at this budget"
        ),
        "num_tests": num_tests,
        "alpha": float(alpha),
        "per_test_alpha": per_test_alpha,
        "probability_roundoff_tolerance": PROBABILITY_TOLERANCE,
        "reference_input_mass": {
            basis: fsum(probabilities.values())
            for basis, probabilities in reference_probabilities.items()
        },
        "tests": tests,
    }
