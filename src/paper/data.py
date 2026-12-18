"""Loading and joining training results, IDAC datasets, predictions and holdout splits."""

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

TRIPLET_COLUMNS = ["cation", "anion", "solute"]
CATEGORY_COLUMNS = {
    "Cation family": "cation_family_id",
    "Anion family": "anion_family_id",
    "Solute": "solute_id",
}
# Predictions are exported as float32, so y_true only matches the dataset target to ~1e-6.
TARGET_TOLERANCE = 1e-5


def load_training_results(path):
    """Read results.csv (one row per run) and split ``run_name`` into ``model_family`` and integer ``version``."""
    results = pd.read_csv(path)
    parts = results["run_name"].str.extract(r"^(?P<model_family>.+)_v(?P<version>\d+)$")
    unparsed = results.loc[parts["version"].isna(), "run_name"].tolist()
    if unparsed:
        raise ValueError(f"Run names without a _vN suffix: {unparsed}")
    results["model_family"] = parts["model_family"]
    results["version"] = parts["version"].astype(int)
    return results.sort_values(["model_family", "version"], kind="stable").reset_index(drop=True)


def dataset_comparison(og, clean):
    """Long frame of γ∞, ln γ∞ and temperature (K) for the original and the clean dataset."""
    return pd.concat(
        [
            pd.DataFrame({"gamma": og["idac"], "ln_gamma": og["value"], "temperature": og["T"], "dataset": "Original"}),
            pd.DataFrame(
                {"gamma": clean["og_value"], "ln_gamma": clean["value"], "temperature": clean["og_temperature"], "dataset": "Clean"}
            ),
        ],
        ignore_index=True,
    )


def _check_aligned(predictions, metadata, name):
    if len(predictions) != len(metadata):
        raise ValueError(f"Row count mismatch: predictions={len(predictions)}, {name}={len(metadata)}")
    if not np.array_equal(predictions["smiles"].to_numpy(), metadata["smiles"].to_numpy()):
        raise ValueError(f"SMILES order differs between predictions and {name}")
    mismatch = np.abs(predictions["y_true"].to_numpy() - metadata["value"].to_numpy()).max()
    if mismatch > TARGET_TOLERANCE:
        raise ValueError(f"y_true differs from {name}.value by up to {mismatch:.3g}")


def _add_errors(frame):
    frame["error"] = frame["y_pred"] - frame["y_true"]
    frame["absolute_error"] = frame["error"].abs()
    return frame


def join_fit(predictions, clean, holdout):
    """Row-wise join of fitted-data predictions with the clean dataset and the holdout split (all share row order)."""
    _check_aligned(predictions, clean, "clean data")
    if not np.array_equal(holdout["position"].to_numpy(), np.arange(len(clean))):
        raise ValueError("Holdout positions are not 0..n-1 aligned with the clean data")
    if not np.array_equal(holdout["solute"].to_numpy(), clean["solute_smiles"].to_numpy()):
        raise ValueError("Holdout solutes differ from the clean data at the same positions")

    joined = pd.concat(
        [
            predictions.rename(columns={"value": "y_pred"}).reset_index(drop=True),
            holdout[["position", *TRIPLET_COLUMNS, "group", "group_name", "is_val"]].reset_index(drop=True),
            clean.drop(columns=["smiles", "value"]).reset_index(drop=True),
        ],
        axis=1,
    )
    joined["partition"] = np.where(joined["is_val"], "validation", "train")
    return _add_errors(joined)


def join_experimental(predictions, metadata):
    """Row-wise join of experimental-data predictions with their dataset metadata."""
    _check_aligned(predictions, metadata, "experimental data")
    joined = pd.concat(
        [
            predictions.rename(columns={"value": "y_pred"}).reset_index(drop=True),
            metadata.drop(columns=["smiles", "value"]).reset_index(drop=True),
        ],
        axis=1,
    )
    return _add_errors(joined)


def top5_plus_other(values):
    values = values.fillna("missing").astype(str)
    top_values = values.value_counts().head(5).index
    return values.where(values.isin(top_values), "other")


def category_errors(frame, columns=None):
    """Long frame of errors labelled with the five most frequent values of each category column (rest pooled as 'other')."""
    columns = columns or CATEGORY_COLUMNS
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "error": frame["error"].to_numpy(),
                    "absolute_error": frame["absolute_error"].to_numpy(),
                    "category": top5_plus_other(frame[source]).to_numpy(),
                    "category_group": label,
                }
            )
            for label, source in columns.items()
        ],
        ignore_index=True,
    )


def slope_accuracy(frame, columns=None):
    """Per cation-anion-solute triplet: 1 if the fitted ln(gamma) vs 1/T slope has the true sign for the prediction, else 0.

    The slope is a linear least-squares fit over all points of the triplet (``og_temperature`` in K), done once on
    ``y_true`` and once on ``y_pred``. Triplets with fewer than two distinct temperatures are dropped. Layout matches
    ``category_errors`` (``accuracy`` is the binary value).
    """
    columns = columns or CATEGORY_COLUMNS
    records = []
    for _, group in frame.groupby(TRIPLET_COLUMNS, dropna=False):
        inverse_t = (1.0 / group["og_temperature"]).to_numpy()
        if np.unique(inverse_t).size < 2:
            continue
        true_slope = np.polyfit(inverse_t, group["y_true"].to_numpy(), 1)[0]
        pred_slope = np.polyfit(inverse_t, group["y_pred"].to_numpy(), 1)[0]
        records.append(
            {"accuracy": int(np.sign(true_slope) == np.sign(pred_slope)), **{source: group[source].iloc[0] for source in columns.values()}}
        )
    per_triplet = pd.DataFrame(records)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "accuracy": per_triplet["accuracy"].to_numpy(),
                    "category": top5_plus_other(per_triplet[source]).to_numpy(),
                    "category_group": label,
                }
            )
            for label, source in columns.items()
        ],
        ignore_index=True,
    )


def one_value_per_triplet(frame, seed=42):
    """Keep one randomly chosen temperature per cation-anion-solute triplet."""
    sampled = frame.groupby(TRIPLET_COLUMNS, dropna=False, group_keys=False).sample(n=1, random_state=seed).reset_index(drop=True)
    assert not sampled.duplicated(TRIPLET_COLUMNS).any()
    return sampled


def sample_series(clean, experimental, n=50, seed=42, exclude=()):
    """Random SMILES (cation.anion.solute series) with both fitted and experimental points, minus ``exclude``."""
    shared = sorted((set(clean["smiles"]) & set(experimental["smiles"])) - set(exclude))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(shared, size=min(n, len(shared)), replace=False).tolist())


# First matching rule wins; ordered from the most to the least specific functional group.
SOLUTE_FAMILY_RULES = [
    ("Water", "[OX2H2]"),
    ("Nitro", "[N+](=O)[O-]"),
    ("Nitrile", "C#N"),
    ("Carboxylic acid", "C(=O)[OX2H1]"),
    ("Ester", "[#6]C(=O)O[#6]"),
    ("Ester", "O=COC"),
    ("Aldehyde", "[CX3H1](=O)[#6,#1]"),
    ("Ketone", "[#6][CX3](=O)[#6]"),
    ("Amine", "[NX3;!$(NC=O)]"),
    ("Amide", "NC=O"),
    ("Alcohol", "[CX4][OX2H]"),
    ("Phenol", "c[OX2H]"),
    ("Halogenated", "[F,Cl,Br,I]"),
    ("Ether", "[OD2]([#6])[#6]"),
    ("Sulfur", "[#16]"),
    ("Aromatic", "a"),
    ("Alkyne", "C#C"),
    ("Alkene", "C=C"),
    ("Alkane", "[CX4]"),
]
_COMPILED_RULES = [(name, Chem.MolFromSmarts(smarts)) for name, smarts in SOLUTE_FAMILY_RULES]


def solute_family(smiles):
    """Functional-group family of a solute SMILES (the first matching rule in ``SOLUTE_FAMILY_RULES``)."""
    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return "Other"
    return next((name for name, pattern in _COMPILED_RULES if molecule.HasSubstructMatch(pattern)), "Other")


def family_pair_table(frame, row_column, column_column):
    """Per family pair: mean absolute error, number of systems (unique SMILES) and number of points.

    Rows without a family in either column are skipped."""
    grouped = frame.dropna(subset=[row_column, column_column]).groupby([row_column, column_column])
    return grouped.agg(mae=("absolute_error", "mean"), systems=("smiles", "nunique"), points=("smiles", "size")).reset_index()
