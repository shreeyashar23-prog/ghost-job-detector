"""Render a self-contained, interactive HTML dashboard (no server, no CDN).

The page embeds a compact JSON payload and draws every chart with plain SVG,
so it works on GitHub Pages, from a file, or anywhere else static.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .labels import STALE_DAYS

TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def _payload(res: dict) -> dict:
    df: pd.DataFrame = res["df"]
    m = res["metrics"]
    imp = res["result"].importance.reset_index(names="feature")
    sv = res["result"].shap_values
    # direction: correlation between feature value and its SHAP value (numeric only)
    X = df.assign(text_score=df["ghost_score"])[sv.columns]
    dirs = {}
    for f in sv.columns:
        x = pd.to_numeric(X[f], errors="coerce") if X[f].dtype.name != "category" else None
        if x is not None and x.notna().sum() > 10 and x.std() > 0:
            dirs[f] = round(float(x.corr(sv[f])), 2)
    post = df.sort_values("ghost_score", ascending=False)
    cols = ["company", "title", "location", "family", "seniority", "age_days", "is_open",
            "ghost_score", "has_salary", "label_reason", "url", "reasons", "source", "is_relist",
            "title_count", "department"]
    rows = []
    for r in post[cols].itertuples(index=False):
        rows.append([
            r.company, r.title, (r.location if isinstance(r.location, str) else "")[:60], r.family, r.seniority,
            None if pd.isna(r.age_days) else int(r.age_days), bool(r.is_open),
            round(float(r.ghost_score), 3), int(r.has_salary), r.label_reason, r.url,
            [x["text"] for x in json.loads(r.reasons)], [x["dir"] == "up" for x in json.loads(r.reasons)],
            r.source, bool(r.is_relist), int(r.title_count), (r.department if isinstance(r.department, str) else "")[:50],
        ])
    return {
        "fields": ["company", "title", "location", "family", "seniority", "age", "open", "score",
                   "salary", "reason", "url", "why", "whyUp", "source", "relist", "copies", "dept"],
        "rows": rows,
        "importance": [
            {"feature": r.feature, "label": r.label, "value": round(float(r.mean_abs_shap), 4),
             "dir": dirs.get(r.feature)}
            for r in imp.head(12).itertuples()
        ],
        "metrics": m,
        "staleDays": STALE_DAYS,
        "terms": m.get("top_terms", {}),
        "daily": [{"date": k, "open": v} for k, v in sorted(m["daily_open_postings"].items())],
    }


def build(res: dict, site_dir: str | Path) -> Path:
    site = Path(site_dir)
    site.mkdir(parents=True, exist_ok=True)
    data = json.dumps(_payload(res), separators=(",", ":"), default=str)
    data = data.replace("</", "<\\/")  # keep the JSON from closing the script tag
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data)
    out = site / "index.html"
    out.write_text(html)
    return out
