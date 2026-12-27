"""Weak labels for "likely ghost job".

There is no public ground truth for ghost jobs: companies do not announce that
a req was never going to be filled. So we use transparent, observable proxies
(weak supervision) and say so loudly in the README.

A posting is labelled ``ghost = 1`` when any of these hold:

* **stale**     it has been live for ``STALE_DAYS`` or more (most real roles at
                these companies close well inside that window)
* **relisted**  it closed and the same role came back as a new posting
* **evergreen** the text admits there is no specific open role

and ``ghost = 0`` when it closed (was taken down) within ``FILLED_DAYS``.

Early on there are few real closures, so young postings that are still open
stand in for the rest of the negative class. Each fast closure replaces one
stand-in, which keeps the class balance steady while the real examples build
up. Every other posting is left unlabelled: it gets a score, never a label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STALE_DAYS = 90
FILLED_DAYS = 45


def weak_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    stale = df["age_days"] >= STALE_DAYS
    relisted = df["n_relists"] > 0
    evergreen = df["evergreen_hits"] > 0
    fast_close = (~df["is_open"]) & (df["age_days"] < FILLED_DAYS)
    young_open = df["is_open"] & (df["age_days"] < FILLED_DAYS)

    df["flag_stale"] = stale.astype(int)
    df["flag_relisted"] = relisted.astype(int)
    df["flag_evergreen"] = evergreen.astype(int)

    label = pd.Series(np.nan, index=df.index)
    # Replace stand-ins one for one. Switching to closures alone as soon as the
    # first one appears would leave almost no negatives, and the model would
    # then score nearly every posting as a ghost.
    n_standins = max(int(young_open.sum()) - int(fast_close.sum()), 0)
    # Order by a hash of the job key, so the same postings stay picked day to day.
    order = pd.util.hash_pandas_object(df.loc[young_open, "job_key"], index=False)
    standins = order.sort_values().index[:n_standins]
    label[fast_close] = 0
    label[standins] = 0
    label[stale | relisted | evergreen] = 1
    df["ghost_label"] = label
    df["label_reason"] = np.select(
        [evergreen, relisted, stale, fast_close, label == 0],
        ["evergreen wording", "relisted", f"open {STALE_DAYS}+ days", "closed fast", "fresh stand-in"],
        default="unlabelled",
    )
    return df
