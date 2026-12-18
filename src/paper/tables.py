"""LaTeX table builders (booktabs)."""

import numpy as np

ABLATION_SECTIONS = [
    ("R2Score", r"$R^2$ $\uparrow$", True),
    ("MeanAbsoluteError", r"MAE $\downarrow$", False),
    ("MeanSquaredError", r"MSE $\downarrow$", False),
]


def _table_header(title, label, column_spec):
    return [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{{title}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
    ]


def _table_footer():
    return [r"\bottomrule", r"\end{tabular}", r"\end{table}"]


def _runs_caption(summary, families):
    selected = summary[summary["model_family"].isin(families)]
    low, high = selected["n_runs"].min(), selected["n_runs"].max()
    runs = f"{low}" if low == high else f"{low}--{high}"
    versions = ", ".join(sorted(selected["versions"].unique()))
    return rf"Mean $\pm$ std over {runs} runs ({versions}) per model."


def build_ablation_table(summary, steps, holdout_names, holdout_labels, sections=ABLATION_SECTIONS, title="", label="", decimals=3):
    """Ablation table: one block per metric, one row per model family, one column per validation holdout.

    ``steps`` is a list of (model_family, row label); the best mean per column is bold.
    """
    lookup = summary.set_index(["model_family", "metric"])
    families = [family for family, _ in steps]
    n_val = len(holdout_names)
    lines = _table_header(rf"{title} \\{_runs_caption(summary, families)}", label, "l" + "c" * n_val)
    lines += [
        rf" & \multicolumn{{{n_val}}}{{c}}{{\textbf{{Validation}}}} \\",
        rf"\cmidrule(lr){{2-{n_val + 1}}}",
        r"\textbf{Model} & " + " & ".join(rf"\textbf{{{holdout_labels[name]}}}" for name in holdout_names) + r" \\",
    ]
    for metric, section_title, higher_is_better in sections:
        columns = [f"val_{name}_{metric}" for name in holdout_names]
        best = {}
        for column in columns:
            means = [lookup.loc[(family, column), "mean"] for family in families]
            best[column] = max(means) if higher_is_better else min(means)

        lines += [r"\midrule", rf"\multicolumn{{{n_val + 1}}}{{l}}{{\textit{{{section_title}}}}} \\", r"\midrule"]
        for family, step_label in steps:
            cells = []
            for column in columns:
                row = lookup.loc[(family, column)]
                mean_text = f"{row['mean']:.{decimals}f}"
                if np.isclose(row["mean"], best[column]):
                    mean_text = rf"\textbf{{{mean_text}}}"
                cells.append(rf"{mean_text} $\pm$ {row['std']:.{decimals}f}")
            lines.append(f"{step_label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + _table_footer())


def build_frame_table(frame, columns, title, label, row_labels=None, index_header="", midrule_before=()):
    """Render ``frame`` rows as a LaTeX table.

    ``columns`` is a list of (column, header, format spec); ``row_labels`` maps index values to display labels and
    ``midrule_before`` lists index values that get a rule above them.
    """
    row_labels = row_labels or {}
    lines = _table_header(title, label, "l" + "c" * len(columns))
    lines.append(rf"\textbf{{{index_header}}} & " + " & ".join(rf"\textbf{{{header}}}" for _, header, _ in columns) + r" \\")
    lines.append(r"\midrule")
    for index, row in frame.iterrows():
        if index in midrule_before:
            lines.append(r"\midrule")
        cells = [format(row[column], spec) for column, _, spec in columns]
        lines.append(f"{row_labels.get(index, index)} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + _table_footer())
