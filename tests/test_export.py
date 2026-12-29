"""Contract export: round trip, bit order, tampering, and decision-rule integrity."""

from hashlib import sha256
import json

import pytest
from qiskit import QuantumCircuit, qpy

from phasecheck import export
from phasecheck.circuits import bell_state
from phasecheck.export import (
    CONTRACT_FILE,
    REFERENCE_FILE,
    TEST_FILE,
    check_circuit_against_contract,
    check_counts_against_contract,
    export_contract,
    load_contract,
    sample_contract_settings,
    setting_seed,
)
from phasecheck.selection import fixed_schedule
from phasecheck.statistics import MeasurementBatch, compare_measurements

DEMO_SEED = 20261003


@pytest.fixture
def bell_contract(tmp_path):
    contract_dir = tmp_path / "bell"
    export_contract(bell_state(), fixed_schedule(2), contract_dir, seed=DEMO_SEED)
    return contract_dir


def rewrite_contract(contract_dir, change):
    path = contract_dir / CONTRACT_FILE
    contract = json.loads(path.read_text())
    change(contract)
    path.write_text(json.dumps(contract))
    return path


def test_round_trip_keeps_schedule_probabilities_and_reproducible_seeds(bell_contract):
    contract, reference = load_contract(bell_contract / CONTRACT_FILE)

    assert {path.name for path in bell_contract.iterdir()} == {
        CONTRACT_FILE,
        REFERENCE_FILE,
        TEST_FILE,
    }
    assert contract["schedule"] == ["ZZ", "XX", "YY", "XY"]
    assert contract["expected_probabilities"]["YY"] == pytest.approx(
        {"00": 0.0, "01": 0.5, "10": 0.5, "11": 0.0}, abs=1e-12
    )
    assert reference == bell_state()
    first = sample_contract_settings(contract, reference)
    assert first == sample_contract_settings(contract, reference)
    assert [setting["seed"] for setting in first] == [
        setting_seed(DEMO_SEED, index) for index in range(4)
    ]
    assert len({setting["seed"] for setting in first}) == 4


def test_reference_passes_and_phase_flip_fails_with_the_recorded_seed(bell_contract):
    contract, reference = load_contract(bell_contract / CONTRACT_FILE)
    flipped = check_circuit_against_contract(contract, bell_state(phase_flip=True))
    rejected = {
        (test["basis"], tuple(test["qubits"]))
        for test in flipped["comparison"]["tests"]
        if test["rejected"]
    }

    # Seeded demonstration only: a correct circuit can still alarm under another seed.
    assert not check_circuit_against_contract(contract, reference)["detected"]
    assert flipped["detected"]
    assert rejected == {("XX", (0, 1)), ("YY", (0, 1))}


def test_asymmetric_state_keeps_q0_first_axes_and_q0_right_outcomes(tmp_path):
    one_on_qubit_zero = QuantumCircuit(2)
    one_on_qubit_zero.x(0)
    export_contract(one_on_qubit_zero, ["ZZ", "XZ"], tmp_path / "asymmetric", seed=7)
    contract, reference = load_contract(tmp_path / "asymmetric" / CONTRACT_FILE)
    one_on_qubit_one = QuantumCircuit(2)
    one_on_qubit_one.x(1)

    # Displayed strings read q1 q0, so |q1=0, q0=1> is "01".
    assert contract["expected_probabilities"]["ZZ"]["01"] == pytest.approx(1.0)
    # "XZ" measures q0 along X and q1 along Z: q1 stays 0, q0 splits evenly.
    assert contract["expected_probabilities"]["XZ"] == pytest.approx(
        {"00": 0.5, "01": 0.5, "10": 0.0, "11": 0.0}, abs=1e-12
    )
    assert check_circuit_against_contract(contract, one_on_qubit_one)["detected"]
    assert not check_circuit_against_contract(contract, reference)["detected"]


def test_corrupted_reference_bytes_are_rejected_before_parsing(bell_contract):
    reference_path = bell_contract / REFERENCE_FILE
    corrupted = bytearray(reference_path.read_bytes())
    corrupted[-1] ^= 0xFF
    reference_path.write_bytes(bytes(corrupted))

    with pytest.raises(ValueError, match="hash"):
        load_contract(bell_contract / CONTRACT_FILE)


def test_swapped_reference_with_forged_hash_fails_probability_recomputation(
    bell_contract,
):
    reference_path = bell_contract / REFERENCE_FILE
    with reference_path.open("wb") as stream:
        qpy.dump(bell_state(phase_flip=True), stream)
    forged_digest = sha256(reference_path.read_bytes()).hexdigest()
    path = rewrite_contract(
        bell_contract,
        lambda contract: contract["reference"].update(sha256=forged_digest),
    )

    with pytest.raises(ValueError, match="do not match the reference"):
        load_contract(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda contract: contract.update(format_version=2), "version"),
        (lambda contract: contract.update(format_version=True), "version"),
        (
            lambda contract: contract.update(seed_derivation="different algorithm"),
            "seed derivation",
        ),
        (lambda contract: contract.update(schedule=["ZZ", "XA"]), "per qubit"),
        (lambda contract: contract.update(alpha=1.5), "alpha"),
        (lambda contract: contract.update(shots_per_setting=0), "Shots"),
        (
            lambda contract: contract["bit_convention"].update(outcome_bits="q0-left"),
            "bit convention",
        ),
        (
            lambda contract: contract["expected_probabilities"]["XX"].update(
                {"00": 0.6, "11": 0.4}
            ),
            "do not match",
        ),
        (
            lambda contract: contract["expected_probabilities"]["XX"].pop("01"),
            "every outcome",
        ),
        (
            lambda contract: contract["statistics"].update(per_test_alpha=0.05),
            "decision rule",
        ),
        (lambda contract: contract["statistics"].update(num_tests=3), "decision rule"),
    ],
)
def test_tampered_contract_fields_are_rejected(bell_contract, change, message):
    path = rewrite_contract(bell_contract, change)

    with pytest.raises(ValueError, match=message):
        load_contract(path)


def test_counts_must_follow_the_schedule_and_the_shot_budget(bell_contract):
    contract, reference = load_contract(bell_contract / CONTRACT_FILE)
    settings = sample_contract_settings(contract, reference)

    with pytest.raises(ValueError, match="one counts record"):
        check_counts_against_contract(contract, settings[:3])
    with pytest.raises(ValueError, match="order"):
        check_counts_against_contract(contract, settings[::-1])
    short = [dict(setting) for setting in settings]
    short[0]["counts"] = {"00": 500, "11": 500}
    with pytest.raises(ValueError, match="shot budget"):
        check_counts_against_contract(contract, short)
    fractional = [dict(setting) for setting in settings]
    fractional[1]["counts"] = {"00": 512.0, "11": 512.0}
    with pytest.raises(ValueError, match="integers"):
        check_counts_against_contract(contract, fractional)


def test_repeated_bases_keep_existing_pooling_and_bonferroni(tmp_path):
    export_contract(
        bell_state(), ["ZZ", "ZZ", "XX", "XX"], tmp_path / "repeat", seed=11
    )
    contract, _ = load_contract(tmp_path / "repeat" / CONTRACT_FILE)
    settings = sample_contract_settings(contract, bell_state(phase_flip=True))
    result = check_counts_against_contract(contract, settings)
    direct = compare_measurements(
        {basis: contract["expected_probabilities"][basis] for basis in ("ZZ", "XX")},
        [MeasurementBatch(setting["basis"], setting["counts"]) for setting in settings],
        0.05,
    )

    assert contract["statistics"]["num_tests"] == 2 * 3
    assert contract["statistics"]["per_test_alpha"] == 0.05 / 6
    assert result["comparison"] == direct
    assert {test["shots"] for test in direct["tests"]} == {2048}


def test_a_comparison_that_drops_observables_is_refused(bell_contract, monkeypatch):
    contract, reference = load_contract(bell_contract / CONTRACT_FILE)

    def drop_one_basis(reference_probabilities, batches, alpha):
        kept = [batch for batch in batches if batch.basis != "XY"]
        return compare_measurements(
            {basis: reference_probabilities[basis] for basis in ("ZZ", "XX", "YY")},
            kept,
            alpha,
        )

    monkeypatch.setattr(export, "compare_measurements", drop_one_basis)
    with pytest.raises(RuntimeError, match="decision rule"):
        check_circuit_against_contract(contract, reference)


@pytest.mark.parametrize(
    "budget",
    [{"seed": -1}, {"seed": True}, {"seed": 1, "alpha": 0}, {"seed": 1, "shots": 0}],
)
def test_invalid_budgets_are_rejected_before_anything_is_written(tmp_path, budget):
    with pytest.raises(ValueError):
        export_contract(bell_state(), ["ZZ"], tmp_path / "contract", **budget)
    assert not (tmp_path / "contract").exists()


def test_existing_directories_are_never_overwritten(tmp_path):
    (tmp_path / "contract").mkdir()

    with pytest.raises(FileExistsError):
        export_contract(bell_state(), ["ZZ"], tmp_path / "contract", seed=1)


def test_generated_test_embeds_no_contract_data(tmp_path):
    hostile_name = 'evil"""\nimport os\nos.system("echo pwned")'
    export_contract(
        bell_state(), ["ZZ"], tmp_path / "contract", seed=1, name=hostile_name
    )
    source = (tmp_path / "contract" / TEST_FILE).read_text()

    assert "evil" not in source and "pwned" not in source
    compile(source, TEST_FILE, "exec")
    assert json.loads((tmp_path / "contract" / CONTRACT_FILE).read_text())["name"] == (
        hostile_name
    )


@pytest.mark.parametrize("width", [0, 6, 100])
def test_qubit_limit_is_checked_before_expanding_distributions(
    bell_contract, monkeypatch, width
):
    path = rewrite_contract(
        bell_contract, lambda contract: contract.update(num_qubits=width)
    )

    def unexpected_distribution_expansion(*args):
        raise AssertionError("Reject unsupported widths before enumerating outcomes.")

    monkeypatch.setattr(
        export, "_validate_distribution", unexpected_distribution_expansion
    )
    with pytest.raises(ValueError, match="qubit count"):
        load_contract(path)
