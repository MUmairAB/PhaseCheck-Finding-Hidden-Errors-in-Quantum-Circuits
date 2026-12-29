"""Stable pure-state comparisons for bounded local diagnostics."""

import numpy as np
from qiskit.quantum_info import Statevector

STATE_NORM_TOLERANCE = 1e-12


def _normalized_vector(state: Statevector | np.ndarray) -> np.ndarray:
    amplitudes = np.asarray(
        state.data if isinstance(state, Statevector) else state, dtype=complex
    )
    if amplitudes.ndim != 1 or amplitudes.size == 0:
        raise ValueError("A pure state must be a nonempty one-dimensional vector.")
    if not np.all(np.isfinite(amplitudes)):
        raise ValueError("State amplitudes must be finite.")
    norm_squared = float(np.vdot(amplitudes, amplitudes).real)
    if not np.isfinite(norm_squared) or abs(norm_squared - 1) > STATE_NORM_TOLERANCE:
        raise ValueError("State norm squared must equal one within 1e-12.")
    return amplitudes / np.sqrt(norm_squared)


def pure_state_trace_distance(
    reference_state: Statevector | np.ndarray,
    candidate_state: Statevector | np.ndarray,
) -> float:
    """Compare normalized states up to global phase without near-zero cancellation.

    If d is the norm of the phase-aligned residual, trace distance is
    d * sqrt(1 - d**2 / 4). This preserves small genuine differences that
    subtracting a squared overlap from one can round away.
    """
    reference = _normalized_vector(reference_state)
    candidate = _normalized_vector(candidate_state)
    if reference.shape != candidate.shape:
        raise ValueError("States must have the same dimension.")

    overlap = np.vdot(reference, candidate)
    if abs(overlap) > 0:
        candidate = candidate * np.conj(overlap / abs(overlap))
    residual_norm = float(np.linalg.norm(reference - candidate))
    distance = float(residual_norm * np.sqrt(1 - residual_norm**2 / 4))
    if not np.isfinite(distance) or not 0 <= distance <= 1 + STATE_NORM_TOLERANCE:
        raise ValueError("Computed trace distance is outside its physical range.")
    return min(1.0, distance)
