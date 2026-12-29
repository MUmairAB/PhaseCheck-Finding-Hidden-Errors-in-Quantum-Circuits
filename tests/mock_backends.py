"""Named backends for local runs of the Qollab projects; never uploaded.

The mocks test software behaviour only. They say nothing about how Qollab, IonQ or any
provider behaves. Each one records the circuit names and options of every run() call.

- basic: plain Qiskit BasicSimulator, the default; it records nothing.
- counting: a BasicSimulator subclass that records each run() call.
- permuted: like counting, but each result arrives one position late.
- reversed: like counting, but the results arrive in reverse order.
- short-counts: like counting, but each result loses one shot from its most frequent
  outcome, so every total is one short of the requested shots.
- ionq-noise-model: presents itself to the route classifier as a qiskit_ionq simulator
  with a noise model. Counts are rounded from depolarized exact probabilities and
  total one less than the requested shots, as a rounding shortfall would.
- unknown: an unrecognized backend with the same rounded counts.
"""

import copy
import uuid

import numpy as np
from qiskit import QuantumCircuit
from qiskit.providers import BackendV2, JobStatus, Options
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Statevector
from qiskit.result import Result

# Weight of the uniform mixture added to exact probabilities by the rounded mocks.
DEPOLARIZING_WEIGHT = 0.03


def call_record(run_input, run_options: dict) -> dict:
    circuits = run_input if isinstance(run_input, list) else [run_input]
    return {
        "num_circuits": len(circuits),
        "names": [circuit.name for circuit in circuits],
        "options": dict(run_options),
    }


class RecordingBasicSimulator(BasicSimulator):
    """Qiskit BasicSimulator that keeps a record of every run() call."""

    def __init__(self):
        super().__init__()
        self.run_calls = []

    def run(self, run_input, **run_options):
        self.run_calls.append(call_record(run_input, run_options))
        return super().run(run_input, **run_options)


class TransformedJob:
    """A finished job whose experiment results pass through a transform."""

    def __init__(self, job, transform):
        self._job = job
        self._transform = transform

    def job_id(self) -> str:
        return self._job.job_id()

    def status(self):
        return self._job.status()

    def result(self) -> Result:
        result = copy.copy(self._job.result())
        result.results = self._transform(list(result.results))
        return result


class PermutedResultsSimulator(RecordingBasicSimulator):
    """Result i holds the counts of circuit i - 1, and result 0 those of the last."""

    def run(self, run_input, **run_options):
        job = super().run(run_input, **run_options)
        return TransformedJob(job, lambda results: results[-1:] + results[:-1])


class ReversedResultsSimulator(RecordingBasicSimulator):
    """Results come back in reverse submission order."""

    def run(self, run_input, **run_options):
        job = super().run(run_input, **run_options)
        return TransformedJob(job, lambda results: results[::-1])


def drop_one_shot(results: list) -> list:
    shortened = []
    for experiment in results:
        experiment = copy.deepcopy(experiment)
        counts = experiment.data.counts
        counts[max(counts, key=counts.get)] -= 1
        shortened.append(experiment)
    return shortened


class ShortCountsSimulator(RecordingBasicSimulator):
    """Seeded BasicSimulator counts, each total one short of the requested shots."""

    def run(self, run_input, **run_options):
        job = super().run(run_input, **run_options)
        return TransformedJob(job, drop_one_shot)


class FinishedJob:
    def __init__(self, result: Result):
        self._result = result
        self._job_id = str(uuid.uuid4())

    def job_id(self) -> str:
        return self._job_id

    def status(self):
        return JobStatus.DONE

    def result(self) -> Result:
        return self._result


def rounded_counts(circuit: QuantumCircuit, shots: int) -> dict[str, int]:
    """Depolarized exact probabilities times shots, rounded, totalling shots - 1."""
    for instruction in circuit.data:
        if instruction.operation.name == "measure":
            qubit = circuit.find_bit(instruction.qubits[0]).index
            clbit = circuit.find_bit(instruction.clbits[0]).index
            if qubit != clbit:
                raise ValueError("The mock expects qubit i measured into clbit i.")
    prepared = circuit.remove_final_measurements(inplace=False)
    probabilities = Statevector.from_instruction(prepared).probabilities()
    noisy = (1 - DEPOLARIZING_WEIGHT) * probabilities + DEPOLARIZING_WEIGHT / len(
        probabilities
    )
    counts = np.rint(noisy * shots).astype(int)
    # Move the rounding difference onto the largest bin so the total is shots - 1.
    counts[np.argmax(counts)] -= int(counts.sum()) - (shots - 1)
    return {
        format(outcome, f"0{circuit.num_qubits}b"): int(count)
        for outcome, count in enumerate(counts)
        if count > 0
    }


class RoundedCountsBackend(BackendV2):
    """An unrecognized backend returning rounded, noise-like counts."""

    def __init__(self, name: str = "mock_rounded_counts_simulator"):
        super().__init__(name=name, description="local mock with rounded counts")
        self._target = BasicSimulator().target
        self.run_calls = []

    @property
    def target(self):
        return self._target

    @property
    def max_circuits(self):
        return None

    @classmethod
    def _default_options(cls) -> Options:
        return Options(shots=1024)

    def run(self, run_input, **run_options):
        self.run_calls.append(call_record(run_input, run_options))
        circuits = run_input if isinstance(run_input, list) else [run_input]
        shots = run_options.get("shots", self.options.shots)
        experiments = []
        for circuit in circuits:
            counts = rounded_counts(circuit, shots)
            experiments.append(
                {
                    "shots": shots,
                    "success": True,
                    "data": {
                        "counts": {
                            hex(int(outcome, 2)): count
                            for outcome, count in counts.items()
                        }
                    },
                    "header": {
                        "name": circuit.name,
                        "creg_sizes": [
                            [register.name, register.size] for register in circuit.cregs
                        ],
                        "memory_slots": circuit.num_clbits,
                    },
                }
            )
        result = Result.from_dict(
            {
                "backend_name": self.name,
                "backend_version": "0",
                "job_id": "mock",
                "success": True,
                "results": experiments,
            }
        )
        return FinishedJob(result)


class MockIonQNoiseModelSimulator(RoundedCountsBackend):
    """Looks like a qiskit_ionq simulator with a noise model to the route classifier."""

    def __init__(self):
        super().__init__(name="ionq_simulator")

    @classmethod
    def _default_options(cls) -> Options:
        return Options(shots=1024, noise_model="aria-1")


# phasecheck.backends recognizes IonQ backends by the module of a class in their MRO.
MockIonQNoiseModelSimulator.__module__ = "qiskit_ionq.local_mock"

BACKENDS = {
    "basic": BasicSimulator,
    "counting": RecordingBasicSimulator,
    "permuted": PermutedResultsSimulator,
    "reversed": ReversedResultsSimulator,
    "short-counts": ShortCountsSimulator,
    "ionq-noise-model": MockIonQNoiseModelSimulator,
    "unknown": RoundedCountsBackend,
}


def build_backend(name: str):
    return BACKENDS[name]()
