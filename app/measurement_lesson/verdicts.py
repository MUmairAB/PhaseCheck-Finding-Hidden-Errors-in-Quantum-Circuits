"""Contracts and verdicts through the unchanged PhaseCheck exporter and tests.

Contracts come only from export.export_contract and decisions only from
export.check_counts_against_contract: an exact two-sided binomial test of every
nonempty parity, Bonferroni-corrected at alpha = 0.05. The fixed-four contract reads
the first four settings' counts and the extended contract reads all of them, so both
verdicts use the same counts. Routes without established sampling instead get the
reference's deterministic parities, measured, beside their ideal values.
"""

from pathlib import Path

from phasecheck.contract import measurement_contract, observable_label
from phasecheck.explanations import explain_comparison
from phasecheck.export import check_counts_against_contract, export_contract

from measurement_lesson.run_settings import LessonSection

ALPHA = 0.05


def build_contracts(
    section: LessonSection, shots: int, seed: int, workspace: Path
) -> dict:
    """Export the fixed-four and extended contracts, or record the exact error."""
    name = section.example.name
    contracts = {"error": None}
    try:
        fixed_directory = workspace / f"{name}-fixed-four"
        contracts["fixed"] = {
            "contract": export_contract(
                section.reference,
                list(section.fixed_settings),
                fixed_directory,
                seed=seed,
                shots=shots,
                alpha=ALPHA,
                name=f"{name}-fixed-four",
            ),
            "directory": fixed_directory,
        }
        if section.extra_settings:
            extended_directory = workspace / f"{name}-extended"
            contracts["extended"] = {
                "contract": export_contract(
                    section.reference,
                    section.schedule,
                    extended_directory,
                    seed=seed,
                    shots=shots,
                    alpha=ALPHA,
                    name=f"{name}-extended",
                ),
                "directory": extended_directory,
            }
        else:
            contracts["extended"] = contracts["fixed"]
    except Exception as error:
        contracts["error"] = f"{type(error).__name__}: {error}"
    return contracts


def contract_verdict(contract: dict, counts_by_setting: list[dict]) -> dict:
    """Apply one contract to one circuit's counts, in schedule order."""
    settings = [
        {"basis": basis, "counts": counts}
        for basis, counts in zip(contract["schedule"], counts_by_setting)
    ]
    try:
        result = check_counts_against_contract(contract, settings)
    except ValueError as error:
        return {"detected": None, "verdict": None, "no_verdict_reason": str(error)}
    comparison = result["comparison"]
    failed = [
        {
            "observable": observable_label(test["basis"], test["qubits"]),
            "basis": test["basis"],
            "expected": test["expected_expectation"],
            "observed": test["observed_expectation"],
            "p_value": test["p_value"],
        }
        for test in comparison["tests"]
        if test["rejected"]
    ]
    return {
        "detected": result["detected"],
        "verdict": result["verdict"],
        "num_tests": comparison["num_tests"],
        "per_test_alpha": comparison["per_test_alpha"],
        "failed": failed,
        "explanations": explain_comparison(comparison),
    }


def interpret_verdict(role: str, detected: bool, visible: bool) -> str:
    """What a verdict means, given whether the exact edit is visible here."""
    if role == "reference":
        return "alpha-level alarm" if detected else "as expected"
    if not visible:
        # The candidate's distributions equal the reference's in these settings.
        return "alpha-level alarm" if detected else "blind spot"
    return "as expected" if detected else "missed at this budget"


def section_verdicts(
    section: LessonSection, contracts: dict, counts: dict, candidate_row: dict
) -> dict:
    """Fixed-four and extended verdicts for the reference and the candidate."""
    num_fixed = len(section.fixed_settings)
    verdicts = {}
    for contract_key, visible in (
        ("fixed", candidate_row["visible_to_fixed"]),
        ("extended", candidate_row["visible_to_extended"]),
    ):
        if contract_key == "extended" and not section.extra_settings:
            continue
        contract = contracts[contract_key]["contract"]
        num_settings = num_fixed if contract_key == "fixed" else len(section.schedule)
        verdicts[contract_key] = {}
        for role in ("reference", "candidate"):
            verdict = contract_verdict(contract, counts[role][:num_settings])
            if verdict["detected"] is not None:
                verdict["meaning"] = interpret_verdict(
                    role, verdict["detected"], visible
                )
            verdicts[contract_key][role] = verdict
    return verdicts


def descriptive_parities(section: LessonSection, counts: dict) -> list[dict]:
    """The reference's deterministic parities: ideal value and measured values."""
    rows = []
    for entry in measurement_contract(section.reference, section.schedule):
        if not entry["deterministic"]:
            continue
        setting_index = section.schedule.index(entry["basis"])
        # Bit q of the integer outcome is qubit q, as in the core's parity tests.
        subset_mask = sum(1 << qubit for qubit in entry["qubits"])
        row = {
            "observable": entry["observable"],
            "basis": entry["basis"],
            "ideal_reference": entry["expected_expectation"],
        }
        for role in ("reference", "candidate"):
            setting_counts = counts[role][setting_index]
            total = sum(setting_counts.values())
            odd_count = sum(
                count
                for outcome, count in setting_counts.items()
                if (int(outcome, 2) & subset_mask).bit_count() % 2
            )
            row[f"measured_{role}"] = 1 - 2 * odd_count / total
        rows.append(row)
    return rows
