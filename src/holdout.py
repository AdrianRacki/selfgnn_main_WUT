"""Deterministic holdout-group assignment for train/val splitting.

Six disjoint validation holdout groups can be carved out of the dataset:

- Group 1 (combination): a whole cation/anion combination goes to validation; when
    solute or IL holdout is enabled, the combination is a cation/anion/solute triplet.
    Every component (and, for triplets, the ionic liquid itself) still appears in
    training via other combinations.
- Group 2 (extrapolate): a combination keeps a single point in training, randomly its
  lowest- or highest-temperature one, and all its other points go to validation to test
  temperature extrapolation.
- Group 3 (cation): whole cations (never the most popular ones) go to validation.
- Group 4 (anion): whole anions (never the most popular ones) go to validation.
- Group 5 (solute): whole solutes (never the most popular ones) go to validation.
- Group 6 (il): whole ionic liquids, i.e. cation/anion pairs with all their solutes (never
  the most popular ones), go to validation. Their cation, anion and solutes still appear in
  training with other partners. Requires non-empty solutes; without them it equals Group 1.

Groups 1/2/6 cations and anions are kept disjoint from groups 3/4/5.
"""

import numpy as np
import pandas as pd

GROUP_TRAIN = 0
GROUP_COMBO = 1
GROUP_EXTRAPOLATE = 2
GROUP_CATION = 3
GROUP_ANION = 4
GROUP_SOLUTE = 5
GROUP_IL = 6

GROUP_NAMES = {
    GROUP_TRAIN: "train",
    GROUP_COMBO: "combo_holdout",
    GROUP_EXTRAPOLATE: "extrapolate_holdout",
    GROUP_CATION: "cation_holdout",
    GROUP_ANION: "anion_holdout",
    GROUP_SOLUTE: "solute_holdout",
    GROUP_IL: "il_holdout",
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
        config: mapping/DictConfig with fractions ``combo``/``extrapolate``/``cation``/``anion``/``solute``/``il``
            (each a fraction of the whole dataset) and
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
    extrapolate_frac = float(_cfg(config, "extrapolate", 0.0))
    cation_frac = float(_cfg(config, "cation", 0.0))
    anion_frac = float(_cfg(config, "anion", 0.0))
    solute_frac = float(_cfg(config, "solute", 0.0))
    il_frac = float(_cfg(config, "il", 0.0))
    popular_quantile = float(_cfg(config, "popular_quantile", 0.8))

    if solute_frac > 0.0 and "solute" not in meta:
        raise ValueError("A 'solute' column is required when the solute holdout fraction is positive")
    has_solutes = "solute" in meta and bool((meta["solute"].astype(str) != "").any())
    if il_frac > 0.0 and not has_solutes:
        raise ValueError("Non-empty 'solute' values are required when the il holdout fraction is positive")
    # With IL holdout active, pair-level combos would duplicate group 6, so combos become triplets.
    use_solute_combos = solute_frac > 0.0 or il_frac > 0.0

    target_cation = round(cation_frac * n)
    target_anion = round(anion_frac * n)
    target_solute = round(solute_frac * n)
    target_il = round(il_frac * n)
    target_combo = round(combo_frac * n)
    target_extrapolate = round(extrapolate_frac * n)

    combo_columns = ["cation", "anion", *(["solute"] if use_solute_combos else [])]
    meta["_combo"] = meta[combo_columns].astype(str).agg("||".join, axis=1)
    meta["_il"] = meta[["cation", "anion"]].astype(str).agg("||".join, axis=1)
    cation_positions = {k: np.asarray(v) for k, v in meta.groupby("cation").groups.items()}
    anion_positions = {k: np.asarray(v) for k, v in meta.groupby("anion").groups.items()}
    solute_positions = {k: np.asarray(v) for k, v in meta.groupby("solute").groups.items()} if "solute" in meta else {}
    combo_positions = {k: np.asarray(v) for k, v in meta.groupby("_combo").groups.items()}
    il_positions = {k: np.asarray(v) for k, v in meta.groupby("_il").groups.items()}
    temperatures = meta["temperature"].to_numpy()

    # Popularity measured by number of distinct partner combinations.
    combo_df = meta.drop_duplicates("_combo")[[*combo_columns, "_combo", "_il"]]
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
    held_ils: set = set()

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

    # Group 6: IL holdout (rare cation/anion pairs with all their solutes; components stay in training).
    if target_il > 0:
        with_solute = meta["solute"].astype(str) != ""
        il_solute_count = meta[with_solute].groupby("_il")["solute"].nunique()
        il_pop_thr = il_solute_count.quantile(popular_quantile)
        popular_ils = set(il_solute_count[il_solute_count >= il_pop_thr].index)

        il_df = meta.drop_duplicates("_il")[["cation", "anion", "_il"]]
        il_df = il_df[~il_df["cation"].isin(held_cations) & ~il_df["anion"].isin(held_anions)]
        free_meta = meta[~used]
        cation_il_trainable = free_meta.groupby("cation")["_il"].nunique().to_dict()
        anion_il_trainable = free_meta.groupby("anion")["_il"].nunique().to_dict()
        solute_il_trainable = free_meta[with_solute[~used]].groupby("solute")["_il"].nunique().to_dict()
        solutes = meta["solute"].astype(str).to_numpy()

        eligible = il_df[~il_df["_il"].isin(popular_ils)]
        candidates = list(eligible.itertuples(index=False, name=None))
        count = 0
        for i in rng.permutation(len(candidates)):
            if count >= target_il:
                break
            c, a, il_key = candidates[i]
            pos = il_positions[il_key]
            # Rows already in validation (held solutes) keep their group; the IL stays unseen anyway.
            free = pos[~used[pos]]
            if len(free) == 0:
                continue
            if cation_il_trainable.get(c, 0) <= 1 or anion_il_trainable.get(a, 0) <= 1:
                continue
            il_solutes = set(solutes[free]) - {""}
            if any(solute_il_trainable.get(s, 0) <= 1 for s in il_solutes):
                continue
            groups[free] = GROUP_IL
            is_val[free] = True
            used[free] = True
            held_ils.add(il_key)
            cation_il_trainable[c] -= 1
            anion_il_trainable[a] -= 1
            for s in il_solutes:
                solute_il_trainable[s] -= 1
            count += len(free)

    # Trainable combos: those whose component entities are not fully held out.
    trainable = combo_df[~combo_df["cation"].isin(held_cations) & ~combo_df["anion"].isin(held_anions)]
    trainable = trainable[~trainable["_il"].isin(held_ils)]
    if use_solute_combos:
        trainable = trainable[~trainable["solute"].isin(held_solutes)]
    cation_trainable = trainable.groupby("cation").size().to_dict()
    anion_trainable = trainable.groupby("anion").size().to_dict()
    solute_trainable = trainable.groupby("solute").size().to_dict() if use_solute_combos else {}
    il_trainable = trainable.groupby("_il").size().to_dict()
    candidates = list(trainable.itertuples(index=False, name=None))

    # Group 1: combination holdout (keep every component seen elsewhere in training).
    count = 0
    for i in rng.permutation(len(candidates)):
        if count >= target_combo:
            break
        *entities, combo_key, il_key = candidates[i]
        c, a = entities[:2]
        if cation_trainable.get(c, 0) <= 1 or anion_trainable.get(a, 0) <= 1:
            continue
        if use_solute_combos and solute_trainable.get(entities[2], 0) <= 1:
            continue
        # A triplet must not be the IL's last trainable one, otherwise it would be an IL holdout.
        if use_solute_combos and il_trainable.get(il_key, 0) <= 1:
            continue
        pos = combo_positions[combo_key]
        if used[pos].any():
            continue
        groups[pos] = GROUP_COMBO
        is_val[pos] = True
        used[pos] = True
        cation_trainable[c] -= 1
        anion_trainable[a] -= 1
        il_trainable[il_key] -= 1
        if use_solute_combos:
            solute_trainable[entities[2]] -= 1
        count += len(pos)

    # Group 2: extrapolation holdout (only Tmin or Tmax, chosen at random, stays in training).
    count = 0
    for i in rng.permutation(len(candidates)):
        if count >= target_extrapolate:
            break
        *_, combo_key, _ = candidates[i]
        pos = combo_positions[combo_key]
        if used[pos].any():
            continue
        if len(np.unique(temperatures[pos])) < 2:
            continue
        sorted_pos = pos[np.argsort(temperatures[pos], kind="stable")]
        train_pos = sorted_pos[0] if rng.random() < 0.5 else sorted_pos[-1]
        val_pos = sorted_pos[sorted_pos != train_pos]
        groups[val_pos] = GROUP_EXTRAPOLATE
        is_val[val_pos] = True
        used[sorted_pos] = True
        count += len(val_pos)

    return groups, is_val
