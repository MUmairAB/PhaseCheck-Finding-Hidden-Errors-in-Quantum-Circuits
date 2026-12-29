"""JSON presentation data from the unchanged lesson and PhaseCheck calculations."""

from functools import lru_cache
import json

from measurement_lesson.examples import EXAMPLES, describe_edit, reference_circuit
from measurement_lesson.exact import setting_distributions, visibility_matrix
from measurement_lesson.run_settings import plan_lesson
from phasecheck.coverage import single_edit_mutants


def checked_plan(config_text: str):
    config = json.loads(config_text)
    if not isinstance(config, dict) or set(config) != {
        "example",
        "settings",
        "edit",
        "shots",
    }:
        raise ValueError("Use example, settings, edit and shots only.")
    if config["example"] not in EXAMPLES:
        raise ValueError("Choose bell, cluster3, cluster4 or cluster5.")
    return config, plan_lesson(**config)


@lru_cache(maxsize=32)
def cached_matrix(example_name: str, fixed: tuple, extra: tuple) -> dict:
    reference = reference_circuit(EXAMPLES[example_name])
    return visibility_matrix(reference, list(fixed), list(extra))


def circuit_data(circuit, edit=None) -> dict:
    """Keep instruction order and identify the selected, known gate edit."""
    gates = []
    for index, instruction in enumerate(circuit.data):
        changed = False
        if edit:
            changed_index = edit["index"] + (edit["kind"] == "insert_z")
            changed = index == changed_index and edit["kind"] != "delete"
        gates.append(
            {
                "index": index,
                "name": instruction.operation.name,
                "qubits": [circuit.find_bit(q).index for q in instruction.qubits],
                "changed": changed,
            }
        )
    return {"qubits": circuit.num_qubits, "gates": gates, "edit": edit}


def snapshot(config: dict, plan) -> dict:
    section = plan.sections[0]
    example = section.example
    mutants = single_edit_mutants(section.reference)
    selected = next(m for m in mutants if m["mutant_id"] == section.edit_id)
    matrix = cached_matrix(example.name, section.fixed_settings, section.extra_settings)
    reference = setting_distributions(section.reference, section.schedule)
    candidate = setting_distributions(section.candidate, section.schedule)
    # All visibility decisions come from the existing coverage implementation.
    candidate_row = next(r for r in matrix["rows"] if r["mutant_id"] == section.edit_id)
    return {
        "config": config,
        "title": example.title,
        "num_qubits": example.num_qubits,
        "fixed": list(section.fixed_settings),
        "extra": list(section.extra_settings),
        "stabilizers": list(example.stabilizer_settings),
        "coverage": matrix,
        "selected_edit": {
            "id": section.edit_id,
            "description": describe_edit(selected),
            "specification": selected["edit"],
            "visibility": candidate_row,
        },
        "edits": [
            {"id": m["mutant_id"], "description": describe_edit(m)} for m in mutants
        ],
        "circuits": {
            "reference": circuit_data(section.reference),
            "candidate": circuit_data(
                section.candidate,
                selected["edit"] | {"qubits": selected["gate_qubits"]},
            ),
        },
        "distributions": [
            {
                "basis": first["basis"],
                "reference": first["probabilities"],
                "candidate": second["probabilities"],
            }
            for first, second in zip(reference, candidate)
        ],
        "budget": {
            "circuits": 2 * len(section.schedule) + 3,
            "shots_per_circuit": plan.shots,
            "total_shots": (2 * len(section.schedule) + 3) * plan.shots,
            "mapping_probes": 3,
        },
        "execution": "Exact ideal statevector calculation. No backend job.",
    }


def analyze_json(config_text: str) -> str:
    config, plan = checked_plan(config_text)
    return json.dumps(snapshot(config, plan), allow_nan=False)
