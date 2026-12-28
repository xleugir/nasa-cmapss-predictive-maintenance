"""Reproducible, engine-disjoint validation on complete training trajectories."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from cmapss.data import COLUMNS

FOLDS = range(1, 6)


def make_plan(train: pd.DataFrame) -> pd.DataFrame:
    """Assign one fold and one interruption to each validated training engine."""
    ends = train.groupby("engine_id").cycle.max()
    if (ends <= 20).any():
        raise ValueError("Each engine needs at least 21 cycles")
    plan = pd.DataFrame(index=ends.index)
    plan["cutoff"] = [
        np.random.default_rng([42, int(engine)]).integers(20, end) for engine, end in ends.items()
    ]
    plan["fold"] = 0
    splitter = GroupKFold(n_splits=len(FOLDS))
    groups = train.engine_id
    for fold, (fit, valid) in enumerate(splitter.split(train, groups=groups), 1):
        ids = groups.iloc[valid].unique()
        if groups.iloc[fit].isin(ids).any() or plan.loc[ids, "fold"].ne(0).any():
            raise ValueError("Overlapping engine assignments")
        plan.loc[ids, "fold"] = fold
    if not plan.fold.isin(FOLDS).all():
        raise ValueError("Incomplete validation coverage")
    return plan.reset_index()[["engine_id", "fold", "cutoff"]]


def split_fold(train: pd.DataFrame, plan: pd.DataFrame, fold: int):
    """Return full fitting engines, observed validation prefixes and separate labels."""
    if fold not in FOLDS or not plan.equals(make_plan(train)):
        raise ValueError("Invalid fold or inconsistent validation plan")
    cutoffs = plan.loc[plan.fold == fold].set_index("engine_id").cutoff
    mask = train.engine_id.isin(cutoffs.index)
    fit = train.loc[~mask, COLUMNS].copy()
    observed = train.loc[mask & train.cycle.le(train.engine_id.map(cutoffs)), COLUMNS].copy()
    ends = train.loc[mask].groupby("engine_id").cycle.max()
    if not observed.groupby("engine_id").size().eq(cutoffs).all():
        raise ValueError("Incomplete validation history")
    truth = cutoffs.rename("cycle").to_frame()
    truth["rul"] = ends - cutoffs
    truth["failure_30"] = truth.rul.between(1, 30).astype("int8")
    return fit, observed, truth.reset_index()
