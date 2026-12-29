"""Exact ideal results: per-setting distributions and the visibility matrix.

Everything here is computed from statevectors; no backend is involved.
coverage.coverage_map lists, for every enumerated single-gate edit, each local Pauli
setting whose ideal outcome distribution changes. A matrix cell is visible when its
setting is in that list, so the matrix reuses the core's own tolerances. Blind edits
are grouped into distinct states up to global phase.
"""

from qiskit import QuantumCircuit

from phasecheck.coverage import (
    EQUIVALENCE_TOLERANCE,
    coverage_map,
    single_edit_mutants,
)
from phasecheck.execution import ideal_state, state_probabilities
from phasecheck.states import pure_state_trace_distance

# Outcomes with smaller exact probability are numerical zeros, not support.
SUPPORT_TOLERANCE = 1e-12


def setting_distributions(reference: QuantumCircuit, settings: list[str]) -> list[dict]:
    """Exact outcome probabilities per setting; outcome strings are q0-right."""
    reference_state = ideal_state(reference)
    num_outcomes = 2**reference.num_qubits
    summaries = []
    for basis in settings:
        probabilities = state_probabilities(reference_state, basis)
        support = sorted(
            outcome
            for outcome, probability in probabilities.items()
            if probability > SUPPORT_TOLERANCE
        )
        uniform_on_support = all(
            abs(probabilities[outcome] - 1 / len(support)) <= SUPPORT_TOLERANCE
            for outcome in support
        )
        summaries.append(
            {
                "basis": basis,
                "probabilities": probabilities,
                "support": support,
                "max_probability": max(probabilities.values()),
                "uniform_on_support": uniform_on_support,
                "flat": uniform_on_support and len(support) == num_outcomes,
            }
        )
    return summaries


def visibility_matrix(
    reference: QuantumCircuit, fixed_settings: list[str], extra_settings: list[str]
) -> dict:
    """Which settings see each single-gate edit, for the fixed four and with extras."""
    settings = list(fixed_settings) + list(extra_settings)
    mutants = single_edit_mutants(reference)
    coverage = coverage_map(reference, settings, mutants=mutants)
    rows = []
    for row in coverage["mutants"]:
        revealing_settings = set(row["revealing_bases"])
        visible_by_setting = [basis in revealing_settings for basis in settings]
        rows.append(
            {
                "mutant_id": row["mutant_id"],
                "input_equivalent": row["status"] == "input_equivalent",
                "visible_by_setting": visible_by_setting,
                "visible_to_fixed": any(visible_by_setting[: len(fixed_settings)]),
                "visible_to_extended": row["status"] == "visible",
                "trace_distance": row["trace_distance"],
            }
        )
    state_changing_rows = [row for row in rows if not row["input_equivalent"]]
    circuits_by_id = {mutant["mutant_id"]: mutant["circuit"] for mutant in mutants}
    blind_to_fixed = [
        row["mutant_id"] for row in state_changing_rows if not row["visible_to_fixed"]
    ]
    blind_to_extended = [
        row["mutant_id"]
        for row in state_changing_rows
        if not row["visible_to_extended"]
    ]
    return {
        "settings": settings,
        "num_fixed": len(fixed_settings),
        "rows": rows,
        "num_edits": len(rows),
        "num_input_equivalent": len(rows) - len(state_changing_rows),
        "fixed": blind_summary(reference, blind_to_fixed, circuits_by_id),
        "extended": blind_summary(reference, blind_to_extended, circuits_by_id),
        "coverage_counts": coverage["counts"],
    }


def blind_summary(
    reference: QuantumCircuit,
    blind_ids: list[str],
    circuits_by_id: dict[str, QuantumCircuit],
) -> dict:
    """Group blind edits into distinct states and name single-Z equivalents."""
    single_z_states = {}
    for qubit in range(reference.num_qubits):
        z_error = reference.copy()
        z_error.z(qubit)
        single_z_states[f"Z on q{qubit}"] = ideal_state(z_error)
    groups = []
    for mutant_id in blind_ids:
        state = ideal_state(circuits_by_id[mutant_id])
        for group in groups:
            if (
                pure_state_trace_distance(group["state"], state)
                <= EQUIVALENCE_TOLERANCE
            ):
                group["mutant_ids"].append(mutant_id)
                break
        else:
            groups.append({"state": state, "mutant_ids": [mutant_id]})
    distinct_states = []
    for group in groups:
        equals = next(
            (
                label
                for label, z_state in single_z_states.items()
                if pure_state_trace_distance(z_state, group["state"])
                <= EQUIVALENCE_TOLERANCE
            ),
            None,
        )
        distinct_states.append({"mutant_ids": group["mutant_ids"], "equals": equals})
    return {
        "count": len(blind_ids),
        "mutant_ids": blind_ids,
        "edit_kinds": sorted({mutant_id.split("@")[0] for mutant_id in blind_ids}),
        "distinct_states": distinct_states,
    }
