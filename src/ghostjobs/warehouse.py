"""A tiny file-based warehouse of postings over time.

Three Parquet tables live in ``data/warehouse``:

* ``postings``  one row per job ever seen (latest attributes + first/last seen)
* ``sightings`` one row per (job, snapshot day): the time series
* ``runs``      one row per (company, snapshot day): did the fetch succeed, how many jobs

Keeping the description once per job (not once per day) keeps the repo small
enough to commit a snapshot every day from GitHub Actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .schema import COLUMNS

POSTINGS = "postings.parquet"
SIGHTINGS = "sightings.parquet"
RUNS = "runs.parquet"


def job_key(df: pd.DataFrame) -> pd.Series:
    return df["source"] + ":" + df["company"] + ":" + df["job_id"].astype(str)


@dataclass
class Warehouse:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _read(self, name: str) -> pd.DataFrame:
        p = self.root / name
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    def _write(self, df: pd.DataFrame, name: str) -> None:
        df.to_parquet(self.root / name, index=False, compression="zstd")

    @property
    def postings(self) -> pd.DataFrame:
        return self._read(POSTINGS)

    @property
    def sightings(self) -> pd.DataFrame:
        return self._read(SIGHTINGS)

    @property
    def runs(self) -> pd.DataFrame:
        return self._read(RUNS)

    def ingest(self, snapshot: pd.DataFrame, runs: pd.DataFrame, snapshot_date: str) -> dict:
        """Merge one day's snapshot. Idempotent: re-ingesting the same day replaces it."""
        snap = snapshot.reindex(columns=COLUMNS).copy()
        snap["job_key"] = job_key(snap)
        snap = snap.drop_duplicates("job_key", keep="last")
        snap["snapshot_date"] = snapshot_date

        # sightings: replace this day's rows
        sig = self.sightings
        if not sig.empty:
            sig = sig[sig["snapshot_date"] != snapshot_date]
        new_sig = snap[["job_key", "snapshot_date", "updated_at"]]
        sig = pd.concat([sig, new_sig], ignore_index=True) if not sig.empty else new_sig
        self._write(sig, SIGHTINGS)

        # runs log
        r = self.runs
        if not r.empty:
            r = r[r["snapshot_date"] != snapshot_date]
        runs = runs.assign(snapshot_date=snapshot_date)
        r = pd.concat([r, runs], ignore_index=True) if not r.empty else runs
        self._write(r, RUNS)

        # postings: rebuild first/last seen from sightings, latest attributes from newest snapshot
        old = self.postings
        if not old.empty:
            keep = old[~old["job_key"].isin(snap["job_key"])]
            post = pd.concat([keep, snap[COLUMNS + ["job_key"]]], ignore_index=True)
        else:
            post = snap[COLUMNS + ["job_key"]].copy()
        stats = sig.groupby("job_key").agg(
            first_seen=("snapshot_date", "min"),
            last_seen=("snapshot_date", "max"),
            n_sightings=("snapshot_date", "nunique"),
            n_updates=("updated_at", lambda s: max(s.dropna().nunique() - 1, 0)),
        )
        post = post.drop(columns=[c for c in stats.columns if c in post.columns])
        post = post.merge(stats, left_on="job_key", right_index=True, how="left")
        self._write(post, POSTINGS)
        return {"jobs_in_snapshot": len(snap), "jobs_tracked": len(post)}
