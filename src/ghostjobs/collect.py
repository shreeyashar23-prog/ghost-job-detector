"""Fetch every configured job board and write one snapshot into the warehouse."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from .schema import COLUMNS
from .sources import FETCHERS
from .warehouse import Warehouse

log = logging.getLogger(__name__)


def load_companies(path: str | Path) -> dict[str, list[str]]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    return {src: list(cfg.get(src) or []) for src in FETCHERS}


def collect(companies: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, runs = [], []
    for source, slugs in companies.items():
        fetch = FETCHERS[source]
        for slug in slugs:
            t0 = time.time()
            try:
                jobs = fetch(slug)
                ok, err = True, None
            except Exception as e:  # one bad board must not sink the whole run
                jobs, ok, err = [], False, f"{type(e).__name__}: {e}"[:300]
                log.warning("%s/%s failed: %s", source, slug, err)
            rows.extend(jobs)
            runs.append({"source": source, "company": slug, "ok": ok and bool(jobs),
                         "n_jobs": len(jobs), "error": err, "seconds": round(time.time() - t0, 2)})
            log.info("%-10s %-16s %4d jobs", source, slug, len(jobs))
    return pd.DataFrame(rows, columns=COLUMNS), pd.DataFrame(runs)


def run(config: str | Path, warehouse_dir: str | Path, snapshot_date: str | None = None) -> dict:
    snapshot_date = snapshot_date or datetime.now(timezone.utc).date().isoformat()
    snap, runs = collect(load_companies(config))
    wh = Warehouse(Path(warehouse_dir))
    stats = wh.ingest(snap, runs, snapshot_date)
    stats.update(boards_ok=int(runs["ok"].sum()), boards_total=len(runs), snapshot_date=snapshot_date)
    return stats
