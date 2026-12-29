"""Check the Run-settings form values before any circuit is measured or submitted.

The form passes example, settings, edit and shots as typed by the person pressing Run.
Checking an edit enumerates the reference's single-gate edits, but no measurement
circuit is built and nothing is submitted until every value passes. Each problem
becomes one short line of the error message.
"""

from dataclasses import dataclass

from qiskit import QuantumCircuit

from phasecheck.coverage import single_edit_mutants
from phasecheck.execution import MAX_QUBITS
from phasecheck.selection import fixed_schedule

from measurement_lesson.examples import (
    EXAMPLE_CHOICES,
    EXAMPLES,
    TOUR_EXAMPLES,
    LessonExample,
    describe_edit,
    reference_circuit,
)

MAX_EXTRA_SETTINGS = 6
# A typo such as 10**9 shots would exhaust browser memory long before it finished.
MAX_SHOTS = 100_000
TOUR_HINT = (
    "In the tour, settings and edit apply to cluster4; the Bell opener is fixed."
)


class RunSettingsError(ValueError):
    """Form values the lesson cannot use; each line of the message is one problem."""


@dataclass(frozen=True)
class LessonSection:
    example: LessonExample
    reference: QuantumCircuit
    candidate: QuantumCircuit
    edit_id: str
    edit_description: str
    fixed_settings: tuple[str, ...]
    extra_settings: tuple[str, ...]
    # "stabilizers", "none" or "custom"; "opener" for the tour's fixed Bell opener.
    settings_source: str
    is_tour_opener: bool

    @property
    def schedule(self) -> list[str]:
        return list(self.fixed_settings + self.extra_settings)


@dataclass(frozen=True)
class LessonPlan:
    example: str
    settings: str
    edit: str
    shots: int
    sections: tuple[LessonSection, ...]

    @property
    def max_qubits(self) -> int:
        return max(section.example.num_qubits for section in self.sections)


def plan_lesson(example, settings, edit, shots) -> LessonPlan:
    """Return the validated lesson, or raise RunSettingsError listing every problem."""
    problems = []
    example_name = _checked_example_name(example, problems)
    _check_shots(shots, problems)
    for parameter, value in (("settings", settings), ("edit", edit)):
        if not isinstance(value, str):
            problems.append(f"{parameter} must be text, not {type(value).__name__}.")
    sections = []
    if example_name and isinstance(settings, str) and isinstance(edit, str):
        if example_name == "tour":
            opener, main_example = (EXAMPLES[name] for name in TOUR_EXAMPLES)
            sections.append(_section(opener, "none", "auto", True, problems))
            problems_before_main = len(problems)
            sections.append(_section(main_example, settings, edit, False, problems))
            if len(problems) > problems_before_main:
                problems.append(TOUR_HINT)
        else:
            sections.append(
                _section(EXAMPLES[example_name], settings, edit, False, problems)
            )
    if problems:
        raise RunSettingsError("\n".join(problems))
    return LessonPlan(
        example=example_name,
        settings=settings.strip(),
        edit=edit.strip(),
        shots=shots,
        sections=tuple(sections),
    )


def _checked_example_name(example, problems: list[str]) -> str | None:
    if not isinstance(example, str):
        problems.append(f"example must be text, not {type(example).__name__}.")
        return None
    name = example.strip().lower()
    if name not in EXAMPLE_CHOICES:
        problems.append(
            f"example {example.strip()!r} is unknown; "
            f"choose one of: {', '.join(EXAMPLE_CHOICES)}."
        )
        return None
    return name


def _check_shots(shots, problems: list[str]) -> None:
    if isinstance(shots, bool) or not isinstance(shots, int):
        problems.append(f"shots must be a whole number, not {type(shots).__name__}.")
    elif shots <= 0:
        problems.append(f"shots must be a positive whole number; got {shots}.")
    elif shots > MAX_SHOTS:
        problems.append(f"shots must be at most {MAX_SHOTS:,}; got {shots:,}.")


def _section(
    example: LessonExample,
    settings_text: str,
    edit_text: str,
    is_tour_opener: bool,
    problems: list[str],
) -> LessonSection | None:
    if example.num_qubits > MAX_QUBITS:
        problems.append(f"{example.name} has more than {MAX_QUBITS} qubits.")
        return None
    reference = reference_circuit(example)
    fixed_settings = tuple(fixed_schedule(example.num_qubits))
    if is_tour_opener:
        extra_settings, settings_source = (), "opener"
    else:
        extra_settings, settings_source = _extra_settings(
            settings_text, example, fixed_settings, problems
        )
    mutant = _chosen_edit(edit_text, example, reference, problems)
    if mutant is None:
        return None
    return LessonSection(
        example=example,
        reference=reference,
        candidate=mutant["circuit"].copy(name=f"{example.name}-candidate"),
        edit_id=mutant["mutant_id"],
        edit_description=describe_edit(mutant),
        fixed_settings=fixed_settings,
        extra_settings=extra_settings,
        settings_source=settings_source,
        is_tour_opener=is_tour_opener,
    )


def _extra_settings(
    settings_text: str,
    example: LessonExample,
    fixed_settings: tuple[str, ...],
    problems: list[str],
) -> tuple[tuple[str, ...], str]:
    keyword = settings_text.strip().lower()
    if keyword == "stabilizers":
        return example.stabilizer_settings, "stabilizers"
    if keyword == "none":
        return (), "none"
    if not keyword:
        problems.append(
            "settings is empty; type stabilizers, none, or bases such as XZXZ,ZXZX."
        )
        return (), "custom"
    entries = [entry.strip().upper() for entry in settings_text.split(",")]
    if len(entries) > MAX_EXTRA_SETTINGS:
        problems.append(
            f"settings lists {len(entries)} bases; at most {MAX_EXTRA_SETTINGS} "
            "extra settings are allowed."
        )
    accepted = []
    for entry in entries:
        invalid_axes = sorted(set(entry) - set("XYZ"))
        if not entry:
            problems.append("settings has an empty entry between commas.")
        elif invalid_axes:
            problems.append(
                f"setting {entry!r} contains {', '.join(map(repr, invalid_axes))}; "
                "use only X, Y and Z."
            )
        elif len(entry) != example.num_qubits:
            problems.append(
                f"setting {entry} has {len(entry)} axes, but {example.name} needs "
                f"{example.num_qubits}: one X, Y or Z per qubit, q0 first."
            )
        elif entry in fixed_settings:
            problems.append(
                f"setting {entry} is already one of the fixed four "
                f"({', '.join(fixed_settings)})."
            )
        elif entry in accepted:
            problems.append(f"setting {entry} is listed twice.")
        else:
            accepted.append(entry)
    return tuple(accepted), "custom"


def _chosen_edit(
    edit_text: str,
    example: LessonExample,
    reference: QuantumCircuit,
    problems: list[str],
) -> dict | None:
    mutants = single_edit_mutants(reference)
    requested = edit_text.strip().lower()
    edit_id = example.default_edit if requested == "auto" else requested
    for mutant in mutants:
        if mutant["mutant_id"] == edit_id:
            return mutant
    edit_ids = ", ".join(mutant["mutant_id"] for mutant in mutants)
    problems.append(
        f"edit {edit_text.strip()!r} is not an edit of {example.name}; "
        f"use auto or one of: {edit_ids}."
    )
    return None
