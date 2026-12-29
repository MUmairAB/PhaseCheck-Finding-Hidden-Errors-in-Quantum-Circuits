"""Backend adapter: verdicts, bit mapping, records, and failure handling without loss.

The real backend here is Qiskit's local BasicSimulator. Scripted subclasses keep its
transpilation target but inject provider failures. These tests validate software
behavior, not IonQ or Qollab compatibility.
"""

import json
from copy import deepcopy

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.providers import JobStatus
from qiskit.providers.basic_provider import BasicSimulator

from phasecheck import backends
from phasecheck.backends import (
    LOCAL_EXECUTION_MODE,
    integration_check,
    job_seed,
    normalized_counts,
    resume_contract_run,
    run_contract_on_backend,
    setting_circuits,
)
from phasecheck.circuits import bell_state
from phasecheck.export import (
    CONTRACT_FILE,
    export_contract,
    load_contract,
    setting_seed,
)
from phasecheck.selection import fixed_schedule

DEMO_SEED = 20261003


@pytest.fixture(autouse=True)
def no_retrieval_pause(monkeypatch):
    monkeypatch.setattr(backends, "RETRIEVAL_PAUSE_SECONDS", 0.0)


@pytest.fixture
def bell_contract(tmp_path):
    export_contract(bell_state(), fixed_schedule(2), tmp_path / "bell", seed=DEMO_SEED)
    return load_contract(tmp_path / "bell" / CONTRACT_FILE)


class ScriptedJob:
    """Wraps a finished local job and replays scripted provider behavior."""

    def __init__(self, local_job, statuses=None, status_errors=0, counts=None):
        self.local_job = local_job
        self.statuses = list(statuses or [JobStatus.DONE])
        self.status_errors = status_errors
        self.counts = counts

    def job_id(self):
        return self.local_job.job_id()

    def status(self):
        if self.status_errors:
            self.status_errors -= 1
            raise ConnectionError("transient network error")
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def result(self):
        result = self.local_job.result()
        if self.counts is None:
            return result
        return ScriptedResult(self.counts)


class ScriptedResult:
    def __init__(self, counts):
        self.results = [object()]
        self.counts = counts

    def get_counts(self, experiment=None):
        return dict(self.counts)

    def to_dict(self):
        return {"results": [{"data": {"counts": dict(self.counts)}}]}


class ScriptedBackend(BasicSimulator):
    """BasicSimulator's target for transpilation, with scripted jobs and a job store."""

    def __init__(self, make_job=None, fail_on_submission=None, submission_error=None):
        super().__init__()
        self.make_job = make_job or (lambda index, local_job: ScriptedJob(local_job))
        self.fail_on_submission = fail_on_submission
        self.submission_error = submission_error
        self.submissions = 0
        self.jobs_by_id = {}

    def run(self, run_input, **options):
        self.submissions += 1
        if self.submissions == self.fail_on_submission:
            raise self.submission_error or ConnectionError("submission timed out")
        job = self.make_job(self.submissions - 1, super().run(run_input, **options))
        self.jobs_by_id[job.job_id()] = job
        return job

    def retrieve_job(self, job_id):
        return self.jobs_by_id[job_id]


class IonQShapedBackend(ScriptedBackend):
    """Local scripted backend with the known provider's name/options interface."""

    __module__ = "qiskit_ionq.ionq_backend"

    def __init__(self, noise_model, name="ionq_simulator"):
        super().__init__()
        self.name = name
        self.options.update_options(noise_model=noise_model)


@pytest.fixture
def ionq_111_version(monkeypatch):
    original = backends.metadata.version
    monkeypatch.setattr(
        backends.metadata,
        "version",
        lambda name: "1.1.1" if name == "qiskit-ionq" else original(name),
    )


def test_known_rounded_provider_is_refused_even_when_counts_would_sum_correctly(
    bell_contract, tmp_path, ionq_111_version
):
    contract, reference = bell_contract
    backend = IonQShapedBackend("forte-1")
    backend.make_job = lambda index, job: ScriptedJob(
        job, counts={"00": 512, "11": 512}
    )

    with pytest.raises(ValueError, match="sampled counts"):
        run_bell(contract, reference, tmp_path, backend=backend)
    record = json.loads((tmp_path / "run.json").read_text())
    assert backend.submissions == 0
    assert not record["counts_semantics"]["eligible_for_parity_tests"]
    assert "rounds" in record["counts_semantics"]["conversion"]
    assert record["status"] == "failed" and "verdict" not in record


def test_known_provider_semantics_cannot_be_overridden(ionq_111_version):
    backend = IonQShapedBackend("forte-1")
    with pytest.raises(ValueError, match="conflict"):
        backends.backend_counts_semantics(backend, {}, "sampled_counts")
    ideal = backends.backend_counts_semantics(IonQShapedBackend("ideal"), {})
    assert ideal["eligible_for_parity_tests"] is True


def test_resume_rejects_an_altered_significance_threshold(bell_contract, tmp_path):
    contract, reference = bell_contract
    backend = ScriptedBackend(
        make_job=lambda index, job: ScriptedJob(job, statuses=[JobStatus.RUNNING])
    )
    with pytest.raises(TimeoutError):
        run_bell(contract, reference, tmp_path, backend=backend, timeout_seconds=0)
    altered = deepcopy(contract)
    altered["alpha"] = 0.5
    altered["statistics"]["per_test_alpha"] = 0.5 / altered["statistics"]["num_tests"]
    # A zero timeout makes a regression fail at once instead of polling for 900 s.
    with pytest.raises(ValueError, match="different contract"):
        resume_contract_run(altered, tmp_path / "run.json", backend, timeout_seconds=0)
    assert backend.submissions == 4


# The expected routes follow how qiskit-ionq 1.1.1 converts probabilities to counts.
@pytest.mark.parametrize(
    ("backend_noise", "run_options", "name", "conversion", "eligible"),
    [
        ("ideal", {}, "ionq_simulator", "draws shots", True),
        ("ideal", {"noise_model": "aria-1"}, "ionq_simulator", "draws shots", False),
        ("aria-1", {}, "ionq_simulator", "rounds", False),
        ("ideal", {}, "ionq_qpu.aria-1", "rounds", False),
    ],
)
def test_ionq_111_routes_separate_conversion_from_sampling(
    ionq_111_version, backend_noise, run_options, name, conversion, eligible
):
    semantics = backends.backend_counts_semantics(
        IonQShapedBackend(backend_noise, name=name), run_options
    )

    assert conversion in semantics["conversion"]
    assert semantics["eligible_for_parity_tests"] is eligible
    # Ineligible routes state what is unknown instead of calling the counts unsampled.
    assert eligible or semantics["sampling"].startswith("not established")
    assert ("backend_noise_model" in semantics) == (name == "ionq_simulator")


def test_unknown_provider_versions_stay_unverified_unless_declared(monkeypatch):
    original = backends.metadata.version
    monkeypatch.setattr(
        backends.metadata,
        "version",
        lambda name: "9.9.9" if name == "qiskit-ionq" else original(name),
    )
    backend = IonQShapedBackend("ideal")
    unverified = backends.backend_counts_semantics(backend, {})
    declared = backends.backend_counts_semantics(backend, {}, "sampled_counts")

    assert unverified["conversion"] == "unknown"
    assert not unverified["eligible_for_parity_tests"]
    assert (
        declared["eligible_for_parity_tests"]
        and declared["declared"] == "sampled_counts"
    )
    assert "not verified" in declared["sampling"]


def test_records_without_a_whole_contract_hash_cannot_resume(bell_contract, tmp_path):
    contract, reference = bell_contract
    backend = ScriptedBackend(
        make_job=lambda index, job: ScriptedJob(job, statuses=[JobStatus.RUNNING])
    )
    with pytest.raises(TimeoutError):
        run_bell(contract, reference, tmp_path, backend=backend, timeout_seconds=0)
    record = json.loads((tmp_path / "run.json").read_text())
    del record["contract_sha256"]
    (tmp_path / "run.json").write_text(json.dumps(record))

    with pytest.raises(ValueError, match="predates whole-contract hashes"):
        resume_contract_run(contract, tmp_path / "run.json", backend)


def test_submission_timeout_keeps_the_submission_failed_status(bell_contract, tmp_path):
    contract, reference = bell_contract
    backend = ScriptedBackend(
        fail_on_submission=2,
        submission_error=TimeoutError("The read operation timed out"),
    )

    with pytest.raises(TimeoutError):
        run_bell(contract, reference, tmp_path, backend=backend)
    record = json.loads((tmp_path / "run.json").read_text())

    assert backend.submissions == 2
    assert record["status"] == "submission_failed"
    assert [job["status"] for job in record["jobs"]] == [
        "submitted",
        "submission_failed",
        "planned",
        "planned",
    ]
    assert record["resubmission_note"] == backends.RESUBMISSION_NOTE


def test_interrupted_submission_is_recorded_reraised_and_never_retried(
    bell_contract, tmp_path
):
    contract, reference = bell_contract
    backend = ScriptedBackend(
        fail_on_submission=2, submission_error=KeyboardInterrupt()
    )

    with pytest.raises(KeyboardInterrupt):
        run_bell(contract, reference, tmp_path, backend=backend)
    record = json.loads((tmp_path / "run.json").read_text())

    assert backend.submissions == 2
    assert record["status"] == "interrupted"
    assert [job["status"] for job in record["jobs"]] == [
        "submitted",
        "submission_interrupted",
        "planned",
        "planned",
    ]
    # The interrupted call may have created a job, so reconciliation comes first.
    assert record["resubmission_note"] == backends.RESUBMISSION_NOTE
    with pytest.raises(ValueError, match="job list"):
        resume_contract_run(contract, tmp_path / "run.json", backend)


def test_interrupt_while_waiting_keeps_job_ids_and_resume_completes(
    bell_contract, tmp_path
):
    contract, reference = bell_contract
    interrupt = {"pending": True}

    def interrupted_once(index, local_job):
        job = ScriptedJob(local_job)
        original_status = job.status

        def status():
            if interrupt["pending"]:
                interrupt["pending"] = False
                raise KeyboardInterrupt
            return original_status()

        job.status = status
        return job

    backend = ScriptedBackend(make_job=interrupted_once)
    with pytest.raises(KeyboardInterrupt):
        run_bell(contract, reference, tmp_path, backend=backend)
    record = json.loads((tmp_path / "run.json").read_text())

    assert record["status"] == "interrupted"
    assert all(job["job_id"] for job in record["jobs"])
    assert "resubmission_note" not in record
    resumed = resume_contract_run(contract, tmp_path / "run.json", backend)
    assert resumed["verdict"] == "no discrepancy detected at this budget"
    assert backend.submissions == 4


def test_partial_collection_resumes_without_touching_collected_counts(
    bell_contract, tmp_path
):
    contract, reference = bell_contract
    later_jobs_running = {"value": True}

    def first_done_rest_running(index, local_job):
        job = ScriptedJob(local_job)
        if index > 0:
            job.status = lambda: (
                JobStatus.RUNNING if later_jobs_running["value"] else JobStatus.DONE
            )
        return job

    backend = ScriptedBackend(make_job=first_done_rest_running)
    with pytest.raises(TimeoutError):
        run_bell(contract, reference, tmp_path, backend=backend, timeout_seconds=0.0)
    before = json.loads((tmp_path / "run.json").read_text())
    assert [job["status"] for job in before["jobs"]] == [
        "collected",
        "submitted",
        "submitted",
        "submitted",
    ]

    later_jobs_running["value"] = False
    resume_contract_run(contract, tmp_path / "run.json", backend)
    after = json.loads((tmp_path / "run.json").read_text())

    assert backend.submissions == 4
    assert after["status"] == "completed"
    assert after["jobs"][0]["counts"] == before["jobs"][0]["counts"]
    assert after["jobs"][0]["collected_utc"] == before["jobs"][0]["collected_utc"]
    assert [job["final_status"] for job in after["jobs"]] == ["DONE"] * 4


def test_resume_refuses_a_different_backend_and_non_contract_records(
    bell_contract, tmp_path
):
    contract, reference = bell_contract
    backend = ScriptedBackend(
        make_job=lambda index, job: ScriptedJob(job, statuses=[JobStatus.RUNNING])
    )
    with pytest.raises(TimeoutError):
        run_bell(contract, reference, tmp_path, backend=backend, timeout_seconds=0)
    integration_check(
        BasicSimulator(),
        record_path=tmp_path / "probes.json",
        execution_mode=LOCAL_EXECUTION_MODE,
        seed=DEMO_SEED,
    )

    with pytest.raises(ValueError, match="backend that ran"):
        resume_contract_run(contract, tmp_path / "run.json", IonQShapedBackend("ideal"))
    with pytest.raises(ValueError, match="not a PhaseCheck contract-check record"):
        resume_contract_run(contract, tmp_path / "probes.json", backend)


def run_bell(contract, circuit, tmp_path, backend=None, name="run.json", **options):
    return run_contract_on_backend(
        contract,
        circuit,
        backend or BasicSimulator(),
        record_path=tmp_path / name,
        execution_mode=LOCAL_EXECUTION_MODE,
        seed_option="seed_simulator",
        **options,
    )


def test_setting_circuits_keep_repeats_and_q0_first_axes():
    contract = {"num_qubits": 2, "schedule": ["ZZ", "XZ", "XZ"]}
    circuits = setting_circuits(contract, bell_state())

    assert [circuit.name for circuit in circuits] == [
        "setting-0-ZZ",
        "setting-1-XZ",
        "setting-2-XZ",
    ]
    # "XZ" rotates qubit 0 into the X basis and leaves qubit 1 in Z.
    rotations = [
        (instruction.operation.name, circuits[1].find_bit(instruction.qubits[0]).index)
        for instruction in circuits[1].data[len(bell_state().data) :]
        if instruction.operation.name == "h"
    ]
    assert rotations == [("h", 0)]
    assert all(circuit.num_clbits == 2 for circuit in circuits)


def test_local_backend_reproduces_the_contract_verdicts(bell_contract, tmp_path):
    contract, reference = bell_contract
    passed = run_bell(contract, reference, tmp_path, name="phi-plus.json")
    flipped = run_bell(
        contract, bell_state(phase_flip=True), tmp_path, name="phi-minus.json"
    )
    rejected = {
        (test["basis"], tuple(test["qubits"]))
        for test in flipped["comparison"]["tests"]
        if test["rejected"]
    }

    # Seeded demonstration: a correct circuit can still alarm under another seed.
    assert passed["verdict"] == "no discrepancy detected at this budget"
    assert rejected == {("XX", (0, 1)), ("YY", (0, 1))}
    assert flipped["execution_mode"] == LOCAL_EXECUTION_MODE
    assert any("<X0 X1>" in line for line in flipped["explanations"])


def test_record_keeps_job_ids_seeds_shots_and_raw_results(bell_contract, tmp_path):
    contract, reference = bell_contract
    run_bell(contract, reference, tmp_path)
    record = json.loads((tmp_path / "run.json").read_text())

    assert record["status"] == "completed"
    assert record["backend"]["name"] == "basic_simulator"
    assert record["environment"]["packages"]["qiskit"]
    assert len({job["job_id"] for job in record["jobs"]}) == 4
    assert [job["run_options"]["seed_simulator"] for job in record["jobs"]] == [
        setting_seed(DEMO_SEED, index) for index in range(4)
    ]
    for job in record["jobs"]:
        assert job["requested_shots"] == job["actual_shots"] == 1024
        assert job["raw_result"]["results"][0]["data"]["counts"]
        assert job["transpiled"]["qpy_sha256"]


def test_seeded_local_runs_are_reproducible(bell_contract, tmp_path):
    contract, reference = bell_contract
    first = run_bell(contract, reference, tmp_path, name="first.json")
    second = run_bell(contract, reference, tmp_path, name="second.json")

    assert [setting["counts"] for setting in first["settings"]] == [
        setting["counts"] for setting in second["settings"]
    ]


def test_asymmetric_probes_keep_q0_right_outcomes_through_the_backend(tmp_path):
    findings = integration_check(
        BasicSimulator(),
        record_path=tmp_path / "probes.json",
        execution_mode=LOCAL_EXECUTION_MODE,
        seed=DEMO_SEED,
        seed_option="seed_simulator",
    )

    assert findings["mapping_consistent"]
    assert {row["label"]: row["most_frequent"] for row in findings["mapping"]} == {
        "one-on-q0": "01",
        "one-on-q1": "10",
        "minus-on-q1": "10",
        "minus-i-on-q0": "01",
        "one-on-q2": "100",
    }
    assert all(row["expected_fraction"] == 1.0 for row in findings["mapping"])
    assert findings["all_requested_shots_returned"]
    # Differently seeded duplicates are independent samples.
    assert not findings["duplicates_identical"]


def test_probability_derived_counts_are_flagged_by_the_duplicate_probe(tmp_path):
    def exact_uniform(index, local_job):
        counts = None
        if index >= len(backends.MAPPING_PROBES):
            counts = {"00": 64, "01": 64, "10": 64, "11": 64}
        return ScriptedJob(local_job, counts=counts)

    findings = integration_check(
        ScriptedBackend(make_job=exact_uniform),
        record_path=tmp_path / "probes.json",
        execution_mode="scripted deterministic backend",
        seed=DEMO_SEED,
    )

    assert findings["duplicates_identical"]
    assert findings["duplicates_equal_exact_probabilities_times_shots"]
    assert "possibly derived from exact probabilities" in (
        findings["result_meaning_observation"]
    )


def test_failed_job_keeps_every_job_id_and_is_not_resubmitted(bell_contract, tmp_path):
    contract, reference = bell_contract
    backend = ScriptedBackend(
        make_job=lambda index, local_job: ScriptedJob(
            local_job, statuses=[JobStatus.ERROR] if index == 1 else None
        )
    )

    with pytest.raises(RuntimeError, match="ended as ERROR"):
        run_bell(contract, reference, tmp_path, backend=backend)
    record = json.loads((tmp_path / "run.json").read_text())

    assert backend.submissions == 4
    assert record["status"] == "failed"
    assert all(job["job_id"] for job in record["jobs"])
    assert [job["status"] for job in record["jobs"]] == [
        "collected",
        "job_failed",
        "submitted",
        "submitted",
    ]
    assert [job.get("final_status") for job in record["jobs"]] == [
        "DONE",
        "ERROR",
        None,
        None,
    ]


def test_each_job_id_reaches_disk_before_the_next_submission(bell_contract, tmp_path):
    contract, reference = bell_contract
    record_path = tmp_path / "run.json"
    ids_on_disk = []

    def saved_job_ids():
        record = json.loads(record_path.read_text())
        return sum(1 for entry in record["jobs"] if entry["job_id"])

    def observed_job(index, local_job):
        # A crash at this point would leave only what is already on disk.
        ids_on_disk.append(saved_job_ids())
        job = ScriptedJob(local_job)
        original_status = job.status

        def status():
            ids_on_disk.append(saved_job_ids())
            return original_status()

        job.status = status
        return job

    run_bell(
        contract, reference, tmp_path, backend=ScriptedBackend(make_job=observed_job)
    )

    # Submissions see 0, 1, 2, 3 saved IDs; the first status poll sees all four.
    assert ids_on_disk[:5] == [0, 1, 2, 3, 4]


def test_submission_errors_are_recorded_and_never_retried(bell_contract, tmp_path):
    contract, reference = bell_contract
    backend = ScriptedBackend(fail_on_submission=2)

    with pytest.raises(ConnectionError):
        run_bell(contract, reference, tmp_path, backend=backend)
    record = json.loads((tmp_path / "run.json").read_text())

    assert backend.submissions == 2
    assert record["status"] == "submission_failed"
    assert record["jobs"][0]["job_id"] and record["jobs"][1]["job_id"] is None
    assert record["jobs"][1]["status"] == "submission_failed"
    assert "check the provider's job list" in record["resubmission_note"]


def test_transient_status_errors_are_retried_within_the_bound(bell_contract, tmp_path):
    contract, reference = bell_contract
    recovering = ScriptedBackend(
        make_job=lambda index, local_job: ScriptedJob(local_job, status_errors=2)
    )
    result = run_bell(contract, reference, tmp_path, backend=recovering, name="ok.json")
    record = json.loads((tmp_path / "ok.json").read_text())

    assert result["verdict"] == "no discrepancy detected at this budget"
    assert all(len(job["retrieval_errors"]) == 2 for job in record["jobs"])

    failing = ScriptedBackend(
        make_job=lambda index, local_job: ScriptedJob(local_job, status_errors=99)
    )
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        run_bell(contract, reference, tmp_path, backend=failing, name="bad.json")
    assert failing.submissions == 4
    assert json.loads((tmp_path / "bad.json").read_text())["status"] == "failed"


def test_timeout_keeps_job_ids_and_resume_collects_without_resubmitting(
    bell_contract, tmp_path
):
    contract, reference = bell_contract
    still_running = {"value": True}

    def slow_job(index, local_job):
        job = ScriptedJob(local_job)
        job.status = lambda: (
            JobStatus.RUNNING if still_running["value"] else JobStatus.DONE
        )
        return job

    backend = ScriptedBackend(make_job=slow_job)
    with pytest.raises(TimeoutError):
        run_bell(contract, reference, tmp_path, backend=backend, timeout_seconds=0.0)
    record = json.loads((tmp_path / "run.json").read_text())
    assert record["status"] == "timed_out"
    assert all(job["job_id"] for job in record["jobs"])

    still_running["value"] = False
    resumed = resume_contract_run(contract, tmp_path / "run.json", backend)
    record = json.loads((tmp_path / "run.json").read_text())

    assert backend.submissions == 4
    assert resumed["verdict"] == "no discrepancy detected at this budget"
    assert record["status"] == "completed" and len(record["resumed_utc"]) == 1
    with pytest.raises(ValueError, match="already complete"):
        resume_contract_run(contract, tmp_path / "run.json", backend)


def test_resume_refuses_runs_without_every_job_id(bell_contract, tmp_path):
    contract, reference = bell_contract
    with pytest.raises(ConnectionError):
        run_bell(
            contract, reference, tmp_path, backend=ScriptedBackend(fail_on_submission=1)
        )

    with pytest.raises(ValueError, match="job list"):
        resume_contract_run(contract, tmp_path / "run.json", ScriptedBackend())


def test_shot_shortfall_is_recorded_and_refused(bell_contract, tmp_path):
    contract, reference = bell_contract
    short = ScriptedBackend(
        make_job=lambda index, local_job: ScriptedJob(
            local_job, counts={"00": 500, "11": 500}
        )
    )

    with pytest.raises(ValueError, match="shot budget") as refusal:
        run_bell(contract, reference, tmp_path, backend=short)
    record = json.loads((tmp_path / "run.json").read_text())

    assert "not samples" in str(refusal.value)
    assert record["status"] == "failed"
    # Every job is collected, with its raw result, before the run is refused.
    assert [job["actual_shots"] for job in record["jobs"]] == [1000] * 4
    assert all(job["raw_result"] for job in record["jobs"])


def test_rounded_totals_are_reported_by_the_integration_check(tmp_path):
    def rounded_duplicates(index, local_job):
        counts = None
        if index >= len(backends.MAPPING_PROBES):
            counts = {"00": 64, "01": 64, "10": 64, "11": 63}
        return ScriptedJob(local_job, counts=counts)

    findings = integration_check(
        ScriptedBackend(make_job=rounded_duplicates),
        record_path=tmp_path / "probes.json",
        execution_mode="scripted rounding backend",
        seed=DEMO_SEED,
    )

    assert not findings["all_requested_shots_returned"]
    assert "rounded from probabilities" in findings["result_meaning_observation"]


def test_32_bit_job_seeds_fit_numpy_random_state_samplers(bell_contract, tmp_path):
    contract, reference = bell_contract
    run_bell(contract, reference, tmp_path, seed_bits=32)
    record = json.loads((tmp_path / "run.json").read_text())
    seeds = [job["run_options"]["seed_simulator"] for job in record["jobs"]]

    assert record["seed_bits"] == 32
    assert seeds == [job_seed(DEMO_SEED, index, 32) for index in range(4)]
    assert len(set(seeds)) == 4 and all(0 <= seed < 2**32 for seed in seeds)
    # qiskit-ionq 1.1.1 samples with RandomState(sampler_seed), which accepts these
    # seeds but rejects 64-bit setting seeds such as the first one here.
    for seed in seeds:
        np.random.RandomState(seed)
    with pytest.raises(ValueError):
        np.random.RandomState(job_seed(DEMO_SEED, 0))


@pytest.mark.parametrize("seed_bits", [16, True, "32"])
def test_unsupported_seed_widths_are_refused_before_any_record(
    bell_contract, tmp_path, seed_bits
):
    contract, reference = bell_contract

    with pytest.raises(ValueError, match="seed_bits"):
        run_bell(contract, reference, tmp_path, seed_bits=seed_bits)
    assert not (tmp_path / "run.json").exists()


@pytest.mark.parametrize(
    ("raw_counts", "message"),
    [
        ({"00": 511.5, "11": 512.5}, "not a nonnegative integer"),
        ({"00": 0.5, "11": 0.5}, "may have returned probabilities"),
        ({"0 0": 1024}, "2-bit string"),
        ({"001": 1024}, "2-bit string"),
        ({"00": -1, "11": 1025}, "not a nonnegative integer"),
        ({}, "no counts"),
    ],
)
def test_counts_must_be_integer_counts_over_n_bit_outcomes(raw_counts, message):
    with pytest.raises(ValueError, match=message):
        normalized_counts(raw_counts, 2)


def test_integer_valued_float_counts_are_accepted_exactly():
    assert normalized_counts({"00": 512.0, "11": 512}, 2) == {"00": 512, "11": 512}


def test_existing_records_and_unlabelled_runs_are_refused(bell_contract, tmp_path):
    contract, reference = bell_contract
    (tmp_path / "run.json").write_text("{}")

    with pytest.raises(FileExistsError):
        run_bell(contract, reference, tmp_path)
    assert (tmp_path / "run.json").read_text() == "{}"
    with pytest.raises(ValueError, match="execution mode"):
        run_contract_on_backend(
            contract,
            reference,
            BasicSimulator(),
            record_path=tmp_path / "unlabelled.json",
            execution_mode=" ",
        )


@pytest.mark.parametrize(
    "options",
    [
        {"run_options": {"shots": 10}},
        {"run_options": {"seed_simulator": 1}, "seed_option": "seed_simulator"},
        {"run_options": {"callback": object()}},
    ],
)
def test_run_options_cannot_override_the_budget_or_escape_the_record(
    bell_contract, tmp_path, options
):
    contract, reference = bell_contract

    with pytest.raises(ValueError):
        run_contract_on_backend(
            contract,
            reference,
            BasicSimulator(),
            record_path=tmp_path / "run.json",
            execution_mode=LOCAL_EXECUTION_MODE,
            **options,
        )
    assert not (tmp_path / "run.json").exists()


def test_circuit_width_must_match_the_contract(bell_contract, tmp_path):
    contract, _ = bell_contract

    with pytest.raises(ValueError, match="qubit count"):
        run_bell(contract, QuantumCircuit(3), tmp_path)
    assert not (tmp_path / "run.json").exists()
