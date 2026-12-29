"""Accessible figures for the lesson; each repeats a text block printed before it.

The figures use one hue and a neutral gray on a light surface. Every cell of the
visibility grid carries a symbol, ● for visible and ○ for blind, so colour is
never the only signal. Matplotlib is imported only when a figure is drawn, so a
plotting failure cannot stop the lesson; the caller reports it, and the text
version printed before the figure stands in.
"""

from math import ceil

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"
SERIES = "#2a78d6"
VISIBLE_FILL = "#86b6ef"
BLIND_FILL = "#f0efec"
VISIBLE_MARK = "●"
BLIND_MARK = "○"


def _pyplot():
    import matplotlib.pyplot as pyplot

    return pyplot


def show(figure) -> None:
    """Render through plt.show(), then close so a later show cannot repeat it."""
    pyplot = _pyplot()
    pyplot.show()
    pyplot.close(figure)


def close_all() -> None:
    """Drop half-built figures after a failure, so no later show repeats them."""
    try:
        _pyplot().close("all")
    except Exception:
        pass


def _style_axes(axes) -> None:
    axes.set_facecolor(SURFACE)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS_LINE)
        axes.spines[side].set_linewidth(0.8)
    axes.tick_params(colors=SECONDARY_INK, labelsize=7, length=2)
    axes.yaxis.grid(True, color=GRIDLINE, linewidth=0.8)
    axes.set_axisbelow(True)


def bell_z_figure(
    figure_number: int,
    title: str,
    reference_probabilities: dict,
    candidate_probabilities: dict,
):
    """Two exact Z-basis histograms on one shared probability axis."""
    pyplot = _pyplot()
    figure, axes_pair = pyplot.subplots(
        1, 2, figsize=(7.0, 2.8), sharey=True, facecolor=SURFACE
    )
    outcomes = list(reference_probabilities)
    panels = (
        ("reference", reference_probabilities),
        ("candidate", candidate_probabilities),
    )
    for axes, (label, probabilities) in zip(axes_pair, panels):
        _style_axes(axes)
        values = [probabilities[outcome] for outcome in outcomes]
        axes.bar(outcomes, values, width=0.45, color=SERIES)
        for position, value in enumerate(values):
            if value > 1e-12:
                axes.text(
                    position,
                    value + 0.015,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=INK,
                )
        axes.set_title(label, fontsize=9, color=INK)
        axes.set_xlabel("outcome, bits q1 q0", fontsize=8, color=SECONDARY_INK)
    axes_pair[0].set_ylabel("exact probability", fontsize=8, color=SECONDARY_INK)
    # Room for the tallest bar and its label; the shared axis keeps heights comparable.
    largest = max(max(probabilities.values()) for _, probabilities in panels)
    axes_pair[0].set_ylim(0, max(0.62, 1.15 * largest))
    figure.suptitle(f"Figure {figure_number} · {title}", fontsize=10, color=INK)
    figure.tight_layout()
    return figure


def distribution_figure(
    figure_number: int,
    title: str,
    distributions: list[dict],
    num_fixed: int,
    num_qubits: int,
):
    """Small multiples of exact outcome probabilities, one panel per setting."""
    pyplot = _pyplot()
    num_columns = min(3, len(distributions))
    num_rows = ceil(len(distributions) / num_columns)
    figure, axes_grid = pyplot.subplots(
        num_rows,
        num_columns,
        figsize=(3.0 * num_columns, 2.3 * num_rows + 0.5),
        sharey=True,
        squeeze=False,
        facecolor=SURFACE,
    )
    largest = max(summary["max_probability"] for summary in distributions)
    for index, axes in enumerate(axes_grid.flat):
        if index >= len(distributions):
            axes.set_visible(False)
            continue
        summary = distributions[index]
        _style_axes(axes)
        outcomes = list(summary["probabilities"])
        axes.bar(
            range(len(outcomes)),
            list(summary["probabilities"].values()),
            width=0.6,
            color=SERIES,
        )
        group = "fixed four" if index < num_fixed else "added"
        axes.set_title(f"{summary['basis']} · {group}", fontsize=9, color=INK)
        axes.set_ylim(0, largest * 1.15)
        # Sixteen bitstring labels fit a panel; thirty-two do not.
        if len(outcomes) <= 16:
            axes.set_xticks(range(len(outcomes)))
            axes.set_xticklabels(outcomes, rotation=90, fontsize=6, family="monospace")
        else:
            axes.set_xticks([])
            axes.set_xlabel(
                f"{len(outcomes)} outcomes, {outcomes[0]} to {outcomes[-1]}",
                fontsize=7,
                color=SECONDARY_INK,
            )
    for axes in axes_grid[:, 0]:
        axes.set_ylabel("exact probability", fontsize=8, color=SECONDARY_INK)
    bit_order = " ".join(f"q{qubit}" for qubit in reversed(range(num_qubits)))
    figure.suptitle(
        f"Figure {figure_number} · {title}\noutcome bits {bit_order}",
        fontsize=10,
        color=INK,
    )
    figure.tight_layout()
    return figure


def visibility_figure(figure_number: int, title: str, matrix: dict, candidate_id: str):
    """Grid of edits by settings; the fixed four and added settings sit apart."""
    from matplotlib.patches import Patch, Rectangle

    pyplot = _pyplot()
    rows, settings = matrix["rows"], matrix["settings"]
    num_fixed = matrix["num_fixed"]
    group_gap = 0.7 if len(settings) > num_fixed else 0.0
    column_positions = [
        index if index < num_fixed else index + group_gap
        for index in range(len(settings))
    ]
    figure, axes = pyplot.subplots(
        figsize=(0.75 * (len(settings) + group_gap) + 3.4, 0.3 * len(rows) + 2.4),
        facecolor=SURFACE,
    )
    axes.set_facecolor(SURFACE)
    for row_index, row in enumerate(rows):
        for column_index, visible in enumerate(row["visible_by_setting"]):
            if row["input_equivalent"]:
                fill, mark, mark_colour = BLIND_FILL, "=", SECONDARY_INK
            elif visible:
                fill, mark, mark_colour = VISIBLE_FILL, VISIBLE_MARK, INK
            else:
                fill, mark, mark_colour = BLIND_FILL, BLIND_MARK, SECONDARY_INK
            x_position = column_positions[column_index]
            # Slightly undersized cells leave a surface-coloured gap between them.
            axes.add_patch(
                Rectangle(
                    (x_position - 0.45, row_index - 0.43),
                    0.9,
                    0.86,
                    facecolor=fill,
                    edgecolor="none",
                )
            )
            axes.text(
                x_position,
                row_index,
                mark,
                ha="center",
                va="center",
                fontsize=9,
                color=mark_colour,
            )
    axes.set_xlim(-0.6, column_positions[-1] + 0.6)
    axes.set_ylim(len(rows) - 0.5, -0.5)
    axes.xaxis.tick_top()
    axes.set_xticks(column_positions)
    axes.set_xticklabels(settings, fontsize=8, color=INK, family="monospace")
    axes.set_yticks(range(len(rows)))
    axes.set_yticklabels(
        [
            (
                f"{row['mutant_id']}  ◀ candidate"
                if row["mutant_id"] == candidate_id
                else row["mutant_id"]
            )
            for row in rows
        ],
        fontsize=8,
        color=INK,
        family="monospace",
    )
    for tick_label in axes.get_yticklabels():
        if tick_label.get_text().endswith("candidate"):
            tick_label.set_fontweight("bold")
    axes.tick_params(length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)
    group_labels = [("fixed four", column_positions[:num_fixed])]
    if group_gap:
        group_labels.append(("added", column_positions[num_fixed:]))
    for label, positions in group_labels:
        axes.text(
            sum(positions) / len(positions),
            -1.45,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
            color=SECONDARY_INK,
            clip_on=False,
        )
    axes.legend(
        handles=[
            Patch(
                facecolor=VISIBLE_FILL,
                label=f"{VISIBLE_MARK} visible: the outcome distribution changes",
            ),
            Patch(
                facecolor=BLIND_FILL,
                label=f"{BLIND_MARK} blind: the outcome distribution is identical",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
        fontsize=8,
    )
    figure.suptitle(f"Figure {figure_number} · {title}", fontsize=10, color=INK)
    figure.tight_layout()
    return figure
