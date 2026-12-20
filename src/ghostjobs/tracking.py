"""Turn raw sightings into a lifecycle per posting, and find reposts.

Key rule: a posting only counts as *closed* when its company's board was fetched
successfully on a later day and the posting was missing. A failed fetch never
closes anything, so a flaky API cannot fake a hiring signal.
"""
from __future__ import annotations

import pandas as pd

from .text import jaccard, normalize, shingles

NEAR_DUP = 0.6  # Jaccard on 5-word shingles; reposts are usually >0.8


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce", format="mixed")


def lifecycle(postings: pd.DataFrame, runs: pd.DataFrame, as_of: str | None = None) -> pd.DataFrame:
    df = postings.copy()
    ok = runs[runs["ok"]].copy()
    ok["snapshot_date"] = pd.to_datetime(ok["snapshot_date"])
    latest_ok = ok.groupby(["source", "company"])["snapshot_date"].max().rename("company_last_ok")
    df = df.join(latest_ok, on=["source", "company"])

    df["first_seen"] = pd.to_datetime(df["first_seen"])
    df["last_seen"] = pd.to_datetime(df["last_seen"])
    df["is_open"] = df["last_seen"] >= df["company_last_ok"]

    # closed date = first successful fetch of that company after the posting was last seen
    closed = df.loc[~df["is_open"], ["job_key", "source", "company", "last_seen"]]
    if len(closed):
        m = closed.merge(ok[["source", "company", "snapshot_date"]], on=["source", "company"])
        m = m[m["snapshot_date"] > m["last_seen"]]
        first_missing = m.groupby("job_key")["snapshot_date"].min()
        df["closed_on"] = df["job_key"].map(first_missing)
    else:
        df["closed_on"] = pd.NaT

    as_of_ts = pd.Timestamp(as_of) if as_of else df["company_last_ok"].max()
    posted = _utc(df["posted_at"]).dt.tz_localize(None)
    # If the ATS gives no publish date, fall back to the day we first saw it.
    df["posted_ts"] = posted.fillna(df["first_seen"])
    df["posted_date_known"] = posted.notna()
    end = df["closed_on"].where(~df["is_open"], as_of_ts)
    df["age_days"] = (end - df["posted_ts"]).dt.days.clip(lower=0)
    df["days_tracked"] = (df["last_seen"] - df["first_seen"]).dt.days

    upd = _utc(df["updated_at"]).dt.tz_localize(None)
    df["days_since_update"] = (as_of_ts - upd).dt.days
    df["refresh_gap_days"] = (upd - df["posted_ts"]).dt.days.clip(lower=0)
    df["as_of"] = as_of_ts
    return df.drop(columns=["company_last_ok"])


def find_reposts(df: pd.DataFrame) -> pd.DataFrame:
    """Add repost/duplicate columns.

    * ``fingerprint``   company + normalized title + normalized location
    * ``cluster_id``    near-duplicate cluster (same fingerprint, similar text)
    * ``cluster_size``  how many distinct job ids share that cluster
    * ``is_relist``     this job id appeared after an earlier id in its cluster closed
    * ``n_relists``     relists in the cluster (the "reposted N times" number)
    * ``title_count``   open postings at the company with the same normalized title
    """
    df = df.copy()
    df["norm_title"] = df["title"].map(normalize)
    df["fingerprint"] = df["company"] + "|" + df["norm_title"] + "|" + df["location"].fillna("").map(normalize)

    cluster = {}
    for fp, g in df.groupby("fingerprint", sort=False):
        if len(g) == 1:
            cluster[g.index[0]] = f"{fp}#0"
            continue
        sh = {i: shingles(t or "") for i, t in g["description"].items()}
        reps: list[tuple[int, set]] = []
        for i in g.sort_values("first_seen").index:
            for n, (_, rs) in enumerate(reps):
                if jaccard(sh[i], rs) >= NEAR_DUP:
                    cluster[i] = f"{fp}#{n}"
                    break
            else:
                cluster[i] = f"{fp}#{len(reps)}"
                reps.append((i, sh[i]))
    df["cluster_id"] = pd.Series(cluster)
    df["cluster_size"] = df.groupby("cluster_id")["job_key"].transform("nunique")

    df = df.sort_values(["cluster_id", "first_seen"])
    prev_closed = df.groupby("cluster_id")["closed_on"].transform(lambda s: s.shift().cummax())
    df["is_relist"] = prev_closed.notna() & (df["first_seen"] >= prev_closed)
    df["n_relists"] = df.groupby("cluster_id")["is_relist"].transform("sum").astype(int)

    open_ = df[df["is_open"]]
    tc = open_.groupby(["company", "norm_title"]).size().rename("title_count")
    df = df.join(tc, on=["company", "norm_title"])
    df["title_count"] = df["title_count"].fillna(1).astype(int)
    return df.sort_index()
