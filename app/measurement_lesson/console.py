"""Console text for the lesson, short enough to read in a screen recording.

Each block of results starts with a tag naming how it was produced: [exact] for
statevector computation with no backend, or the run's tag for counts from the selected
backend. A figure's text version is printed just before the figure itself. Outcome
strings put q0 on the right; setting labels put q0 first.
"""

TITLE = "PhaseCheck · Which errors can your measurements see?"
LIMITS = (
    "Exact visibility covers the enumerated single edits of this reference only.",
    'A pass means "no discrepancy detected at this budget". It is not a proof.',
    "On noise-model or unverified backends, the output shows measured values "
    "without a verdict.",
    "PhaseCheck names failed expectations. It does not locate the faulty gate.",
)
VISIBLE_MARK = "●"
BLIND_MARK = "○"
EQUIVALENT_MARK = "="
# Verdict lines read "    reference  ...": notes start below the verdict text.
NOTE_INDENT = " " * 15
MAX_FAILED_LINES = 4
MAX_DESCRIPTIVE_ROWS = 12


def invalid_settings_lines(problems: list[str]) -> list[str]:
    return [
        "Invalid Run settings, so nothing was submitted:",
        *(f"  - {problem}" for problem in problems),
        "Valid values:",
        "  example   tour, bell, cluster3, cluster4 or cluster5",
        "  settings  stabilizers, none, or bases such as XZXZ,ZXZX (q0 first)",
        "  edit      auto, or an edit id such as insert_z@1:q1",
        "  shots     a whole number from 1 to 100,000",
    ]


def header_lines(plan, route: dict) -> list[str]:
    backend = route["backend"]
    semantics = route["counts_semantics"]
    if route["eligible"]:
        verdict_line = (
            "Verdicts: allowed, because this route returns independent samples of an "
            "ideal simulation."
        )
    else:
        verdict_line = (
            f"Verdicts: none (counts conversion: {semantics['conversion']}; "
            f"sampling: {semantics['sampling']})."
        )
    return [
        f"Backend: {backend['name']} ({backend['class']})",
        f"Execution label: {route['label']}",
        verdict_line,
        f"Run settings: example={plan.example} · settings={plan.settings} · "
        f"edit={plan.edit} · shots={plan.shots}",
        f"Tags: [exact] statevector computation, no backend · {route['tag']} "
        "counts from this run",
    ]


def shot_count(shots: int) -> str:
    return f"{shots} shot" if shots == 1 else f"{shots} shots"


def submission_line(planned: list, shots: int) -> str:
    num_probes = sum(1 for item in planned if item.role == "probe")
    return (
        f"Submitting {len(planned)} circuits in one backend.run call, "
        f"{shot_count(shots)} each ({num_probes} are mapping probes)."
    )


def run_status_lines(submission: dict, mapping: dict | None) -> list[str]:
    if submission["error"]:
        return [
            f"Run failed: {submission['error']}.",
            "No counts are used and no verdicts are given.",
        ]
    if mapping["passed"]:
        outcomes = ", ".join(probe["expected"] for probe in mapping["probes"])
        return [
            f"Mapping probes: {len(mapping['probes'])} of {len(mapping['probes'])} "
            f"gave their known outcome ({outcomes}); results mapped by index."
        ]
    lines = ["Mapping check FAILED, so no counts are used and no verdicts are given:"]
    failed_probes = [probe for probe in mapping["probes"] if not probe["passed"]]
    for probe in failed_probes:
        lines.append(
            f"  {probe['name']} at position {probe['position']} expected "
            f"{probe['expected']}, but {probe['reason']}."
        )
    # Only a usable but wrong outcome is evidence of reordering.
    if any("most_frequent" in probe for probe in failed_probes):
        lines.append(
            "  The results do not line up with the submitted circuits, or their bits "
            "are reordered."
        )
    else:
        lines.append("  The probes' counts were unusable, so the mapping is unknown.")
    return lines


def section_title_lines(number: int, analysis: dict) -> list[str]:
    section = analysis["section"]
    if section.example.name == "bell":
        candidate = (
            "Φ− candidate" if analysis["candidate_is_phi_minus"] else "candidate"
        )
        prefix = "Bell opener" if section.is_tour_opener else "Bell pair"
        title = f"{prefix}: Φ+ reference vs {candidate}"
    else:
        title = f"Cluster lesson: {section.example.title}"
    return [
        f"{number} · {title}",
        f"    candidate edit {section.edit_id}: {section.edit_description}",
    ]


def bell_z_lines(analysis: dict, figure_number: int) -> list[str]:
    reference_probabilities, candidate_probabilities = analysis["z_probabilities"]
    if analysis["z_identical"]:
        comparison = "identical: a Z histogram cannot tell them apart"
    else:
        comparison = "different: the Z histogram already separates them"
    lines = [
        f"  [exact] Z-basis probabilities, text version of figure {figure_number}:"
    ]
    for role, probabilities, note in (
        ("reference", reference_probabilities, ""),
        ("candidate", candidate_probabilities, f"   {comparison}"),
    ):
        listed = " · ".join(
            f"{outcome} {probability:.3f}"
            for outcome, probability in probabilities.items()
            if probability > 1e-12
        )
        lines.append(f"    {role:10} {listed}{note}")
    return lines


def describe_distribution(summary: dict, num_qubits: int) -> str:
    num_outcomes = 2**num_qubits
    support_size = len(summary["support"])
    if summary["flat"]:
        return f"flat: all {num_outcomes} outcomes at 1/{num_outcomes}"
    if summary["uniform_on_support"] and support_size <= 4:
        return (
            f"{support_size} outcomes at 1/{support_size}: "
            f"{' '.join(summary['support'])}"
        )
    if summary["uniform_on_support"]:
        return f"{support_size} outcomes at 1/{support_size}"
    return (
        f"{support_size} outcomes; largest probability "
        f"{summary['max_probability']:.3f}"
    )


def distribution_lines(analysis: dict, figure_number: int) -> list[str]:
    section = analysis["section"]
    num_qubits = section.example.num_qubits
    bit_order = "".join(f"q{qubit}" for qubit in reversed(range(num_qubits)))
    groups = []
    for index, summary in enumerate(analysis["distributions"]):
        group = "fixed four" if index < len(section.fixed_settings) else "added"
        description = describe_distribution(summary, num_qubits)
        if groups and groups[-1][0] == group and groups[-1][2] == description:
            groups[-1][1].append(summary["basis"])
        else:
            groups.append((group, [summary["basis"]], description))
    basis_width = max(len(" ".join(bases)) for _, bases, _ in groups)
    lines = [
        f"  [exact] Reference outcome probabilities, bits {bit_order}, "
        f"text version of figure {figure_number}:"
    ]
    for group, bases, description in groups:
        lines.append(f"    {group:10}  {' '.join(bases):{basis_width}}  {description}")
    return lines


def matrix_lines(analysis: dict, figure_number: int) -> list[str]:
    section = analysis["section"]
    matrix = analysis["matrix"]
    num_fixed = matrix["num_fixed"]
    label_width = max(len(row["mutant_id"]) for row in matrix["rows"]) + 2

    def cells(values: list[str]) -> str:
        """Centre each value under its setting; a bar separates the added settings."""
        centred = [
            f"{value:^{len(basis)}}" for value, basis in zip(values, matrix["settings"])
        ]
        fixed, extra = " ".join(centred[:num_fixed]), " ".join(centred[num_fixed:])
        return (f"{fixed} │ {extra}" if extra else fixed).rstrip()

    lines = [
        f"  [exact] Which edits each setting can see ({VISIBLE_MARK} visible, "
        f"{BLIND_MARK} blind), text version of figure {figure_number}:",
        f"    {'edit':{label_width}}{cells(matrix['settings'])}",
    ]
    for row in matrix["rows"]:
        marks = [_cell_mark(row, visible) for visible in row["visible_by_setting"]]
        marker = "  ◀ candidate" if row["mutant_id"] == section.edit_id else ""
        lines.append(f"    {row['mutant_id']:{label_width}}{cells(marks)}{marker}")
    if matrix["num_input_equivalent"]:
        lines.append("    = leaves the state unchanged (input-equivalent edit)")
    lines.extend(blind_summary_lines(section, matrix))
    return lines


def _cell_mark(row: dict, visible: bool) -> str:
    if row["input_equivalent"]:
        return EQUIVALENT_MARK
    return VISIBLE_MARK if visible else BLIND_MARK


def blind_summary_lines(section, matrix: dict) -> list[str]:
    num_edits = matrix["num_edits"] - matrix["num_input_equivalent"]
    lines = _blind_lines("Fixed four", matrix["fixed"], num_edits)
    if section.extra_settings:
        lines += _blind_lines(
            f"Fixed four + {', '.join(section.extra_settings)}",
            matrix["extended"],
            num_edits,
        )
    elif section.settings_source == "none":
        lines.append("  No extra settings (settings=none).")
    elif section.settings_source == "stabilizers":
        lines.append(f"  No extra settings: {section.example.stabilizer_note}.")
    return lines


def _blind_lines(label: str, blind: dict, num_edits: int) -> list[str]:
    first = f"  [exact] {label}: {blind['count']} of {num_edits} edits blind"
    if blind["count"] == 0:
        return [f"{first}; every enumerated edit is visible."]
    if blind["edit_kinds"] == ["insert_z"]:
        kinds = "all of them inserted Z gates"
    else:
        kinds = f"edit kinds {', '.join(blind['edit_kinds'])}"
    states = blind["distinct_states"]
    labels = [state["equals"] for state in states]
    named = f": {', '.join(labels)}" if all(labels) else ""
    plural = "state" if len(states) == 1 else "states"
    return [
        f"{first}, {kinds};",
        f"          they form {len(states)} distinct {plural}{named}.",
    ]


def verdict_lines(analysis: dict, route: dict) -> list[str]:
    section = analysis["section"]
    verdicts = analysis["verdicts"]
    lines = []
    for contract_key, verdict_pair in verdicts.items():
        any_verdict = next(iter(verdict_pair.values()))
        if contract_key == "fixed":
            heading = "Fixed-four contract"
        else:
            heading = f"Extended contract (+ {', '.join(section.extra_settings)})"
        lines.append(
            f"  {route['tag']} {heading}: {any_verdict['num_tests']} parity tests "
            "at α = 0.05"
        )
        for role, verdict in verdict_pair.items():
            lines.extend(_verdict_role_lines(role, verdict, analysis))
    if len(verdicts) == 2:
        lines.append(
            "  Both contracts read the same counts: each setting was measured once."
        )
    return lines


def _verdict_role_lines(role: str, verdict: dict, analysis: dict) -> list[str]:
    if not verdict["detected"]:
        lines = [f"    {role:10} {verdict['verdict']}"]
    else:
        failed = verdict["failed"]
        observations = [
            f"⟨{test['observable']}⟩ in {test['basis']} expected "
            f"{test['expected']:+.3f}, observed {test['observed']:+.3f}"
            for test in failed[:MAX_FAILED_LINES]
        ]
        if len(failed) > MAX_FAILED_LINES:
            observations.append(
                f"and {len(failed) - MAX_FAILED_LINES} more in the run record"
            )
        first_line = f"    {role:10} discrepancy detected: "
        lines = [first_line + observations[0]]
        lines.extend(" " * len(first_line) + line for line in observations[1:])
    trace_distance = analysis["candidate_row"]["trace_distance"]
    notes = {
        ("candidate", "blind spot"): (
            "A blind spot, not a correct circuit: the edit changes the state",
            f"(trace distance {trace_distance:.3f}), but none of these settings can "
            "see it.",
        ),
        ("reference", "alpha-level alarm"): (
            "An α-level alarm: the reference itself was flagged. On an ideal",
            "simulator this happens with probability at most α = 0.05 per contract.",
        ),
        ("candidate", "alpha-level alarm"): (
            "An α-level alarm: in these settings the candidate's outcome",
            "distributions equal the reference's.",
        ),
        ("candidate", "missed at this budget"): (
            "Missed at this budget: the edit is visible in these settings,",
            "but this sample did not show it.",
        ),
    }
    lines.extend(
        f"{NOTE_INDENT}{note}" for note in notes.get((role, verdict["meaning"]), ())
    )
    return lines


def descriptive_lines(analysis: dict, route: dict) -> list[str]:
    rows = analysis["descriptive"]
    lines = [
        f"  {route['tag']} Deterministic parities of the reference, descriptive only:",
        f"    No verdict: {analysis['no_verdict_reason']}.",
    ]
    if not rows:
        lines.append(
            "    These settings have no deterministic parity for this reference: every "
            "reference expectation is 0, so there is nothing to compare."
        )
    else:
        observable_width = (
            max(len("observable"), *(len(row["observable"]) + 2 for row in rows)) + 2
        )
        lines.append(
            f"    {'observable':{observable_width}}"
            "setting  ideal    reference  candidate"
        )
        for row in rows[:MAX_DESCRIPTIVE_ROWS]:
            observable = f"⟨{row['observable']}⟩"
            lines.append(
                f"    {observable:{observable_width}}{row['basis']:8} "
                f"{row['ideal_reference']:+.3f}   {row['measured_reference']:+.3f}"
                f"     {row['measured_candidate']:+.3f}"
            )
        if len(rows) > MAX_DESCRIPTIVE_ROWS:
            hidden_rows = len(rows) - MAX_DESCRIPTIVE_ROWS
            lines.append(f"    and {hidden_rows} more rows in the run record")
    lines.extend(total_mismatch_lines(analysis))
    return lines


def total_mismatch_lines(analysis: dict) -> list[str]:
    mismatches = analysis["total_mismatches"]
    if not mismatches:
        return []
    totals = sorted({mismatch["total"] for mismatch in mismatches})
    requested = mismatches[0]["requested"]
    return [
        f"    Totals: {len(mismatches)} lesson circuits returned "
        f"{' or '.join(map(str, totals))} of {requested} shots, as rounded "
        "probabilities do."
    ]


def no_counts_lines(analysis: dict, route: dict) -> list[str]:
    return [f"  {route['tag']} No measured results: {analysis['no_verdict_reason']}."]


def export_lines(number: int, export: dict) -> list[str]:
    lines = [f"{number} · Export: {export['summary']}"]
    if export["error"]:
        lines.append(f"    The contract could not be exported: {export['error']}")
    offered = [offer["name"] for offer in export["offers"] if offer["offered"]]
    if offered:
        lines.append(f"    Offered for download: {', '.join(offered)}")
    for offer in export["offers"]:
        if not offer["offered"]:
            lines.append(f"    {offer['name']} was not offered: {offer['error']}")
    return lines


def limits_lines(number: int) -> list[str]:
    return [f"{number} · Limits", *(f"  - {limit}" for limit in LIMITS)]


def timing_line(timings: dict) -> str:
    stages = " · ".join(f"{stage} {seconds:.2f}" for stage, seconds in timings.items())
    return f"Timings (s): {stages}"
