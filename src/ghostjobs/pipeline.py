"""Warehouse -> lifecycle -> reposts -> features -> labels -> model -> outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .features import build_features
from .labels import weak_label
from .model import train
from .tracking import find_reposts, lifecycle
from .warehouse import Warehouse


def company_table(df: pd.DataFrame) -> pd.DataFrame:
    open_ = df[df["is_open"]]
    g = open_.groupby("company")
    t = pd.DataFrame({
        "source": g["source"].first(),
        "open_roles": g.size(),
        "ghost_index": g["ghost_score"].mean().round(3),
        "high_risk_share": g["ghost_score"].apply(lambda s: (s >= 0.6).mean()).round(3),
        "median_age_days": g["age_days"].median(),
        "stale_share": g["flag_stale"].mean().round(3),
        "salary_rate": g["has_salary"].mean().round(3),
        "dup_title_share": g["title_count"].apply(lambda s: (s > 1).mean()).round(3),
        "relists": g["is_relist"].sum().astype(int),
    })
    return t.sort_values("ghost_index", ascending=False)


def analyze(warehouse_dir: str | Path, out_dir: str | Path, as_of: str | None = None) -> dict:
    wh = Warehouse(Path(warehouse_dir))
    postings, runs, sightings = wh.postings, wh.runs, wh.sightings
    if postings.empty:
        raise SystemExit("Warehouse is empty. Run `ghostjobs collect` first.")

    df = lifecycle(postings, runs, as_of)
    df = find_reposts(df)
    df = build_features(df)
    df = weak_label(df)
    res = train(df)
    df["ghost_score"] = res.scores.round(4)
    df["text_score"] = res.text_score.round(4)
    df["reasons"] = res.reasons

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keep = [c for c in df.columns if c not in {"description", "role_text"}]
    df[keep].to_parquet(out / "scored_postings.parquet", index=False)
    comp = company_table(df)
    comp.to_csv(out / "company_ghost_index.csv")
    res.importance.to_csv(out / "feature_importance.csv")

    daily = sightings.groupby("snapshot_date")["job_key"].nunique().rename("open_postings")
    metrics = res.metrics | {
        "as_of": str(df["as_of"].max().date()),
        "snapshots": int(sightings["snapshot_date"].nunique()),
        "companies": int(df["company"].nunique()),
        "open_postings": int(df["is_open"].sum()),
        "label_reasons": df["label_reason"].value_counts().to_dict(),
        "daily_open_postings": daily.to_dict(),
    }
    metrics["top_terms"] = res.top_terms
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return {"df": df, "companies": comp, "metrics": metrics, "result": res}
