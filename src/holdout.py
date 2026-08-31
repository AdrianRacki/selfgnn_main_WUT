"""Deterministic holdout-group assignment for train/val splitting.

Four disjoint validation holdout groups are carved out of the dataset:

- Group 1 (combination): a whole cation/anion combination goes to validation; its
  cation and anion still appear in training via other combinations.
- Group 2 (interpolation): only interior temperature points of a combination go to
  validation (endpoints stay in training) to test temperature interpolation.
- Group 3 (cation): whole cations (never the most popular ones) go to validation.
- Group 4 (anion): whole anions (never the most popular ones) go to validation.

Groups 1/2 cations and anions are kept disjoint from groups 3/4.
"""

import numpy as np
import pandas as pd

GROUP_TRAIN = 0
GROUP_COMBO = 1
GROUP_INTERP = 2
GROUP_CATION = 3
GROUP_ANION = 4

GROUP_NAMES = {
    GROUP_TRAIN: "train",
    GROUP_COMBO: "combo_holdout",
    GROUP_INTERP: "interp_holdout",
    GROUP_CATION: "cation_holdout",
    GROUP_ANION: "anion_holdout",
}


def _cfg(config, key, default):
    getter = getattr(config, "get", None)
    value = getter(key, default) if getter is not None else default
    return default if value is None else value


def assign_holdout_groups(meta: pd.DataFrame, config, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Assign each row to a holdout group and a train/val flag.

    Args:
        meta: DataFrame with columns ``position``, ``cation``, ``anion``, ``temperature``.
            Rows must be ordered by ``position`` (the dataset index).
        config: mapping/DictConfig with fractions ``combo``/``interp``/``cation``/``anion``
            (each a fraction of the whole dataset), ``interp_val_fraction`` and
            ``popular_quantile``.
        seed: RNG seed for reproducible selection.

    Returns:
        ``(groups, is_val)`` int/bool arrays aligned to ``meta`` row order.
    """
    rng = np.random.default_rng(seed)
    meta = meta.sort_values("position").reset_index(drop=True)
    n = len(meta)
    groups = np.zeros(n, dtype=np.int64)
    is_val = np.zeros(n, dtype=bool)
    used = np.zeros(n, dtype=bool)

    combo_frac = float(_cfg(config, "combo", 0.0))
    interp_frac = float(_cfg(config, "interp", 0.0))
    cation_frac = float(_cfg(config, "cation", 0.0))
    anion_frac = float(_cfg(config, "anion", 0.0))
    interp_val_fraction = float(_cfg(config, "interp_val_fraction", 0.25))
    popular_quantile = float(_cfg(config, "popular_quantile", 0.8))

    target_cation = round(cation_frac * n)
    target_anion = round(anion_frac * n)
    target_combo = round(combo_frac * n)
    target_interp = round(interp_frac * n)

    meta["_combo"] = meta["cation"].astype(str) + "||" + meta["anion"].astype(str)
    cation_positions = {k: np.asarray(v) for k, v in meta.groupby("cation").groups.items()}
    anion_positions = {k: np.asarray(v) for k, v in meta.groupby("anion").groups.items()}
    combo_positions = {k: np.asarray(v) for k, v in meta.groupby("_combo").groups.items()}
    temperatures = meta["temperature"].to_numpy()

    # Popularity measured by number of distinct partner combinations.
    combo_df = meta.drop_duplicates("_combo")[["cation", "anion"]]
    cation_combo_count = combo_df.groupby("cation").size()
    anion_combo_count = combo_df.groupby("anion").size()
    cation_pop_thr = cation_combo_count.quantile(popular_quantile)
    anion_pop_thr = anion_combo_count.quantile(popular_quantile)
    popular_cations = set(cation_combo_count[cation_combo_count >= cation_pop_thr].index)
    popular_anions = set(anion_combo_count[anion_combo_count >= anion_pop_thr].index)

    held_cations: set = set()
    held_anions: set = set()

    # Group 3: cation holdout (rare cations only, all their rows to validation).
    eligible = np.array([c for c in cation_combo_count.index if c not in popular_cations], dtype=object)
    count = 0
    for c in rng.permutation(eligible):
        if count >= target_cation:
            break
        pos = cation_positions[c]
        groups[pos] = GROUP_CATION
        is_val[pos] = True
        used[pos] = True
        held_cations.add(c)
        count += len(pos)

    # Group 4: anion holdout (rare anions, disjoint from already-used group-3 rows).
    eligible = np.array([a for a in anion_combo_count.index if a not in popular_anions], dtype=object)
    count = 0
    for a in rng.permutation(eligible):
        if count >= target_anion:
            break
        pos = anion_positions[a]
        if used[pos].any():
            continue
        groups[pos] = GROUP_ANION
        is_val[pos] = True
        used[pos] = True
        held_anions.add(a)
        count += len(pos)

    # Trainable combos: those whose cation and anion are not fully held out.
    trainable = combo_df[~combo_df["cation"].isin(held_cations) & ~combo_df["anion"].isin(held_anions)]
    cation_trainable = trainable.groupby("cation").size().to_dict()
    anion_trainable = trainable.groupby("anion").size().to_dict()
    candidates = list(trainable.itertuples(index=False, name=None))

    # Group 1: combination holdout (keep cation & anion seen elsewhere in training).
    count = 0
    for i in rng.permutation(len(candidates)):
        if count >= target_combo:
            break
        c, a = candidates[i]
        if cation_trainable.get(c, 0) <= 1 or anion_trainable.get(a, 0) <= 1:
            continue
        pos = combo_positions[f"{c}||{a}"]
        if used[pos].any():
            continue
        groups[pos] = GROUP_COMBO
        is_val[pos] = True
        used[pos] = True
        cation_trainable[c] -= 1
        anion_trainable[a] -= 1
        count += len(pos)

    # Group 2: interpolation holdout (interior temperature points only, endpoints stay train).
    count = 0
    for i in rng.permutation(len(candidates)):
        if count >= target_interp:
            break
        c, a = candidates[i]
        pos = combo_positions[f"{c}||{a}"]
        if used[pos].any():
            continue
        n_pts = len(pos)
        if n_pts < 3:
            continue
        sorted_pos = pos[np.argsort(temperatures[pos])]
        interior = np.arange(1, n_pts - 1)
        k = min(max(1, round(interp_val_fraction * n_pts)), len(interior))
        sel = np.unique(np.round(np.linspace(0, len(interior) - 1, k)).astype(int))
        val_pos = sorted_pos[interior[sel]]
        groups[val_pos] = GROUP_INTERP
        is_val[val_pos] = True
        used[sorted_pos] = True
        count += len(val_pos)

    return groups, is_val
