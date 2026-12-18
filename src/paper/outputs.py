"""Saving figures/tables and checking them against the notebook's output registry."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FIGURE_EXTENSIONS = ("png", "pdf")


def save_figure(fig, stem, out_dir, show=True):
    """Save a 600 dpi PNG and an editable-text vector PDF, then display and close the figure."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for extension in FIGURE_EXTENSIONS:
        fig.savefig(out_dir / f"{stem}.{extension}")
    if show:
        plt.show()
    plt.close(fig)


def save_table(stem, out_dir, frame=None, latex=None):
    """Write ``frame`` as CSV and/or ``latex`` as a .tex file under ``out_dir``."""
    if frame is None and latex is None:
        raise ValueError("Nothing to save: pass a frame and/or latex text")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if frame is not None:
        frame.to_csv(out_dir / f"{stem}.csv")
    if latex is not None:
        (out_dir / f"{stem}.tex").write_text(latex + "\n")


def outputs_overview(outputs):
    """One row per registered output, indexed by group and kind."""
    rows = [
        {"group": group, "kind": kind.rstrip("s"), "stem": stem}
        for group, spec in outputs.items()
        for kind in ("tables", "figures")
        for stem in spec.get(kind, [])
    ]
    return pd.DataFrame(rows).set_index(["group", "kind"])


def check_outputs(outputs, figure_dir, table_dir):
    """Return (missing, unregistered) stems: registry entries without files and files without registry entries."""
    figure_dir, table_dir = Path(figure_dir), Path(table_dir)
    figures = {stem for spec in outputs.values() for stem in spec.get("figures", [])}
    tables = {stem for spec in outputs.values() for stem in spec.get("tables", [])}

    missing = sorted(
        [f"figure:{stem}" for stem in figures if not all((figure_dir / f"{stem}.{ext}").exists() for ext in FIGURE_EXTENSIONS)]
        + [f"table:{stem}" for stem in tables if not any(table_dir.glob(f"{stem}.*"))]
    )
    on_disk_figures = {path.stem for path in figure_dir.glob("*") if path.suffix.lstrip(".") in FIGURE_EXTENSIONS}
    on_disk_tables = {path.stem for path in table_dir.glob("*") if path.is_file()}
    unregistered = sorted([f"figure:{stem}" for stem in on_disk_figures - figures] + [f"table:{stem}" for stem in on_disk_tables - tables])
    return missing, unregistered
