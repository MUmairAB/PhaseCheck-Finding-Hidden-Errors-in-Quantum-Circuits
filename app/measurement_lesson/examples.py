"""Lesson examples: reference preparations, default edits and stabilizer settings.

The circuits are built exactly like the project's coverage probe, so its numbers can
be compared. Bell is h(0) then cx(0, 1). A linear cluster state applies H to every
qubit, then CZ along the chain. The two alternating settings XZXZ... and ZXZX...
measure every stabilizer generator of a linear cluster state (Tóth and Gühne,
Phys. Rev. Lett. 94, 060501, 2005).
"""

from dataclasses import dataclass

from qiskit import QuantumCircuit

TOUR_EXAMPLES = ("bell", "cluster4")


@dataclass(frozen=True)
class LessonExample:
    name: str
    title: str
    num_qubits: int
    default_edit: str
    stabilizer_settings: tuple[str, ...]
    stabilizer_note: str


def bell_reference() -> QuantumCircuit:
    circuit = QuantumCircuit(2, name="bell-reference")
    circuit.h(0)
    circuit.cx(0, 1)
    return circuit


def linear_cluster_reference(num_qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits, name=f"cluster{num_qubits}-reference")
    # One H instruction per qubit, then the CZ chain: 2n - 1 gates in total.
    circuit.h(range(num_qubits))
    for qubit in range(num_qubits - 1):
        circuit.cz(qubit, qubit + 1)
    return circuit


def alternating_setting(num_qubits: int, even_axis: str, odd_axis: str) -> str:
    """Measure even_axis on even qubits and odd_axis on odd ones; q0 comes first."""
    return "".join(
        even_axis if qubit % 2 == 0 else odd_axis for qubit in range(num_qubits)
    )


def cluster_example(num_qubits: int) -> LessonExample:
    return LessonExample(
        name=f"cluster{num_qubits}",
        title=f"{num_qubits}-qubit linear cluster state",
        num_qubits=num_qubits,
        default_edit="insert_z@1:q1",
        stabilizer_settings=(
            alternating_setting(num_qubits, "X", "Z"),
            alternating_setting(num_qubits, "Z", "X"),
        ),
        stabilizer_note="the state's two stabilizer settings (Tóth and Gühne, 2005)",
    )


EXAMPLES = {
    "bell": LessonExample(
        name="bell",
        title="Bell pair Φ+",
        num_qubits=2,
        default_edit="insert_z@1:q0",
        # Φ+ is stabilized by ZZ and XX, and both are already in the fixed four.
        stabilizer_settings=(),
        stabilizer_note="its stabilizer settings ZZ and XX are in the fixed four",
    ),
    "cluster3": cluster_example(3),
    "cluster4": cluster_example(4),
    "cluster5": cluster_example(5),
}
EXAMPLE_CHOICES = ("tour", *EXAMPLES)


def reference_circuit(example: LessonExample) -> QuantumCircuit:
    if example.name == "bell":
        return bell_reference()
    return linear_cluster_reference(example.num_qubits)


def describe_edit(mutant: dict) -> str:
    """Plain words for one entry of coverage.single_edit_mutants."""
    edit = mutant["edit"]
    qubit_list = ", ".join(f"q{qubit}" for qubit in mutant["gate_qubits"])
    gate = f"gate {edit['index']} ({mutant['gate']} on {qubit_list})"
    if edit["kind"] == "insert_z":
        return f"a Z on q{edit['qubit']} after {gate}"
    if edit["kind"] == "delete":
        return f"{gate} deleted"
    if edit["kind"] == "reverse_cx":
        return f"control and target of {gate} swapped"
    return f"the angle of {gate} negated"
