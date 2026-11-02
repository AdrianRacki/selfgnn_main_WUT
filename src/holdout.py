"""Deterministic holdout-group assignment for train/val splitting.

Five disjoint validation holdout groups can be carved out of the dataset:

- Group 1 (combination): a whole cation/anion combination goes to validation; when
    solute holdout is enabled, the combination is a cation/anion/solute triplet. Every
    component still appears in training via other combinations.
- Group 2 (interpolation): only interior temperature points of a combination go to
  validation (endpoints stay in training) to test temperature interpolation.
- Group 3 (cation): whole cations (never the most popular ones) go to validation.
- Group 4 (anion): whole anions (never the most popular ones) go to validation.
- Group 5 (solute): whole solutes (never the most popular ones) go to validation.

Groups 1/2 cations and anions are kept disjoint from groups 3/4/5.
"""

import numpy as np
import pandas as pd

GROUP_TRAIN = 0
GROUP_COMBO = 1
GROUP_INTERP = 2
GROUP_CATION = 3
GROUP_ANION = 4
GROUP_SOLUTE = 5

GROUP_NAMES = {
    GROUP_TRAIN: "train",
    GROUP_COMBO: "combo_holdout",
    GROUP_INTERP: "interp_holdout",
    GROUP_CATION: "cation_holdout",
    GROUP_ANION: "anion_holdout",
    GROUP_SOLUTE: "solute_holdout",
}


def _cfg(config, key, default):
    getter = getattr(config, "get", None)
    value = getter(key, default) if getter is not None else default
    return default if value is None else value


def assign_holdout_groups(meta: pd.DataFrame, config, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Assign each row to a holdout group and a train/val flag.

    Args:
        meta: DataFrame with columns ``position``, ``cation``, ``anion``, ``temperature``
            and optionally ``solute``.
            Rows must be ordered by ``position`` (the dataset index).
        config: mapping/DictConfig with fractions ``combo``/``interp``/``cation``/``anion``/``solute``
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
    solute_frac = float(_cfg(config, "solute", 0.0))
    interp_val_fraction = float(_cfg(config, "interp_val_fraction", 0.25))
    popular_quantile = float(_cfg(config, "popular_quantile", 0.8))

    use_solute_combos = solute_frac > 0.0
    if use_solute_combos and "solute" not in meta:
        raise ValueError("A 'solute' column is required when the solute holdout fraction is positive")

    target_cation = round(cation_frac * n)
    target_anion = round(anion_frac * n)
    target_solute = round(solute_frac * n)
    target_combo = round(combo_frac * n)
    target_interp = round(interp_frac * n)

    combo_columns = ["cation", "anion", *(["solute"] if use_solute_combos else [])]
    meta["_combo"] = meta[combo_columns].astype(str).agg("||".join, axis=1)
    cation_positions = {k: np.asarray(v) for k, v in meta.groupby("cation").groups.items()}
    anion_positions = {k: np.asarray(v) for k, v in meta.groupby("anion").groups.items()}
    solute_positions = {k: np.asarray(v) for k, v in meta.groupby("solute").groups.items()} if "solute" in meta else {}
    combo_positions = {k: np.asarray(v) for k, v in meta.groupby("_combo").groups.items()}
    temperatures = meta["temperature"].to_numpy()

    # Popularity measured by number of distinct partner combinations.
    combo_df = meta.drop_duplicates("_combo")[[*combo_columns, "_combo"]]
    cation_combo_count = combo_df.groupby("cation").size()
    anion_combo_count = combo_df.groupby("anion").size()
    cation_pop_thr = cation_combo_count.quantile(popular_quantile)
    anion_pop_thr = anion_combo_count.quantile(popular_quantile)
    popular_cations = set(cation_combo_count[cation_combo_count >= cation_pop_thr].index)
    popular_anions = set(anion_combo_count[anion_combo_count >= anion_pop_thr].index)

    if "solute" in meta:
        solute_combo_count = meta[meta["solute"].astype(str) != ""].groupby("solute")["_combo"].nunique()
    else:
        solute_combo_count = pd.Series(dtype=np.int64)
    solute_pop_thr = solute_combo_count.quantile(popular_quantile)
    popular_solutes = set(solute_combo_count[solute_combo_count >= solute_pop_thr].index)

    held_cations: set = set()
    held_anions: set = set()
    held_solutes: set = set()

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

    # Group 5: solute holdout (rare solutes, disjoint from already-used entity rows).
    eligible = np.array([s for s in solute_combo_count.index if s not in popular_solutes], dtype=object)
    count = 0
    for s in rng.permutation(eligible):
        if count >= target_solute:
            break
        pos = solute_positions[s]
        if used[pos].any():
            continue
        groups[pos] = GROUP_SOLUTE
        is_val[pos] = True
        used[pos] = True
        held_solutes.add(s)
        count += len(pos)

    # Trainable combos: those whose component entities are not fully held out.
    trainable = combo_df[~combo_df["cation"].isin(held_cations) & ~combo_df["anion"].isin(held_anions)]
    if use_solute_combos:
        trainable = trainable[~trainable["solute"].isin(held_solutes)]
    cation_trainable = trainable.groupby("cation").size().to_dict()
    anion_trainable = trainable.groupby("anion").size().to_dict()
    solute_trainable = trainable.groupby("solute").size().to_dict() if use_solute_combos else {}
    candidates = list(trainable.itertuples(index=False, name=None))

    # Group 1: combination holdout (keep every component seen elsewhere in training).
    count = 0
    for i in rng.permutation(len(candidates)):
        if count >= target_combo:
            break
        *entities, combo_key = candidates[i]
        c, a = entities[:2]
        if cation_trainable.get(c, 0) <= 1 or anion_trainable.get(a, 0) <= 1:
            continue
        if use_solute_combos and solute_trainable.get(entities[2], 0) <= 1:
            continue
        pos = combo_positions[combo_key]
        if used[pos].any():
            continue
        groups[pos] = GROUP_COMBO
        is_val[pos] = True
        used[pos] = True
        cation_trainable[c] -= 1
        anion_trainable[a] -= 1
        if use_solute_combos:
            solute_trainable[entities[2]] -= 1
        count += len(pos)

    # Group 2: interpolation holdout (interior temperature points only, endpoints stay train).
    count = 0
    for i in rng.permutation(len(candidates)):
        if count >= target_interp:
            break
        *_, combo_key = candidates[i]
        pos = combo_positions[combo_key]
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
