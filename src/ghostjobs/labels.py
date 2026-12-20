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
Postings that are neither (young and still open) are left unlabelled and only
get a score, never a label.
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
    # On a single snapshot nothing has closed yet; then "young and open" stands
    # in for the negative class (see README: Limitations).
    neg = fast_close if fast_close.any() else young_open
    label[neg] = 0
    label[stale | relisted | evergreen] = 1
    df["ghost_label"] = label
    df["label_reason"] = np.select(
        [evergreen, relisted, stale, label == 0],
        ["evergreen wording", "relisted", f"open {STALE_DAYS}+ days", "closed fast / fresh"],
        default="unlabelled",
    )
    return df
