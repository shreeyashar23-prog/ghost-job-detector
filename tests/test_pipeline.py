"""End-to-end on a synthetic multi-day warehouse: closes, relists, labels, model, dashboard."""
import json

import numpy as np
import pandas as pd
import pytest

from ghostjobs.schema import COLUMNS
from ghostjobs.warehouse import Warehouse

RNG = np.random.default_rng(0)
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo"]
GOOD = ("You will own our {x} pipeline. You'll report to the Director of Data. In your first 90 days "
        "you will ship dbt models in SQL and Python on Snowflake and Airflow. 3+ years. Pay $120,000 - $150,000.")
GHOST = ("Join our talent community! We are always looking for passionate, fast-paced rockstars "
         "for future opportunities. {x}")


def _job(company, jid, title, ghost, posted):
    r = dict.fromkeys(COLUMNS)
    r.update(source="greenhouse", company=company, job_id=str(jid), title=title, location="Remote",
             remote=True, department="Data", posted_at=posted, updated_at=posted, url="u",
             description=(GHOST if ghost else GOOD).format(x=" ".join(WORDS[(jid * 7 + i) % len(WORDS)] for i in range(4))))
    if not ghost:
        r.update(salary_min=120000.0, salary_max=150000.0, salary_currency="USD")
    return r


@pytest.fixture()
def warehouse(tmp_path):
    wh = Warehouse(tmp_path / "wh")
    companies = [f"co{i}" for i in range(8)]
    days = pd.date_range("2026-12-01", periods=6, freq="D")
    jobs = {}
    jid = 0
    for c in companies:
        for k in range(30):
            ghost = k % 3 == 0
            posted = (days[0] - pd.Timedelta(days=int(200 if ghost else RNG.integers(1, 30)))).isoformat()
            jobs[(c, jid)] = (_job(c, jid, f"Data Engineer {k}", ghost, posted), ghost)
            jid += 1
    for d_i, d in enumerate(days):
        rows = []
        for (c, j), (rec, ghost) in jobs.items():
            if not ghost and j % 5 == d_i % 5 and d_i > 2:
                continue  # some good roles close
            rows.append(rec)
        # co0's board fails on day 3: nothing there may be marked closed
        runs = pd.DataFrame([{"source": "greenhouse", "company": c, "ok": not (c == "co0" and d_i == 5),
                              "n_jobs": 1, "error": None, "seconds": 0.1} for c in companies])
        snap = pd.DataFrame([r for r in rows if not (r["company"] == "co0" and d_i == 5)], columns=COLUMNS)
        wh.ingest(snap, runs, str(d.date()))
    # relist: a closed role comes back under a new id
    return wh


def test_ingest_is_idempotent(warehouse):
    before = len(warehouse.sightings)
    snap_day = warehouse.sightings["snapshot_date"].max()
    p = warehouse.postings
    snap = p[p["last_seen"] == snap_day][COLUMNS]
    warehouse.ingest(snap, warehouse.runs[warehouse.runs.snapshot_date == snap_day].drop(columns="snapshot_date"), snap_day)
    assert len(warehouse.sightings) == before


def test_failed_fetch_never_closes(warehouse):
    from ghostjobs.tracking import lifecycle

    lc = lifecycle(warehouse.postings, warehouse.runs)
    co0 = lc[lc.company == "co0"]
    # co0's last successful fetch was day 5 (index 4); anything seen then is open
    assert co0[co0.last_seen == co0.last_seen.max()]["is_open"].all()


def test_reposts_cluster_near_duplicates():
    from ghostjobs.tracking import find_reposts

    base = dict(source="greenhouse", company="a", location="NYC", is_open=False)
    df = pd.DataFrame([
        base | dict(job_key="1", title="Analyst", description=GOOD.format(x="a"),
                    first_seen=pd.Timestamp("2026-01-01"), closed_on=pd.Timestamp("2026-02-01")),
        base | dict(job_key="2", title="Analyst!", description=GOOD.format(x="a"),
                    first_seen=pd.Timestamp("2026-03-01"), closed_on=pd.NaT, is_open=True),
        base | dict(job_key="3", title="Analyst", description="totally different words about sales quotas and travel",
                    first_seen=pd.Timestamp("2026-03-01"), closed_on=pd.NaT, is_open=True),
    ])
    out = find_reposts(df).set_index("job_key")
    assert out.loc["1", "cluster_id"] == out.loc["2", "cluster_id"] != out.loc["3", "cluster_id"]
    assert bool(out.loc["2", "is_relist"]) and out.loc["1", "n_relists"] == 1


def _labelled(n_old, n_young, n_closed):
    from ghostjobs.labels import weak_label

    n = n_old + n_young + n_closed
    return weak_label(pd.DataFrame({
        "job_key": [f"job{i}" for i in range(n)],
        "age_days": [200] * n_old + [10] * (n_young + n_closed),
        "is_open": [True] * (n_old + n_young) + [False] * n_closed,
        "n_relists": 0, "evergreen_hits": 0,
    }))


@pytest.mark.parametrize("n_closed", [0, 1, 40, 100])
def test_closures_replace_standins_one_for_one(n_closed):
    df = _labelled(n_old=80, n_young=100, n_closed=n_closed)
    assert (df["ghost_label"] == 1).sum() == 80
    assert (df["ghost_label"] == 0).sum() == 100
    assert (df.loc[~df["is_open"], "ghost_label"] == 0).all()
    assert (df["label_reason"] == "closed fast").sum() == n_closed


def test_full_pipeline_and_dashboard(warehouse, tmp_path):
    from ghostjobs.dashboard import build
    from ghostjobs.pipeline import analyze

    res = analyze(warehouse.root, tmp_path / "out")
    m = res["metrics"]
    assert m["text_only"]["roc_auc"] > 0.9  # synthetic ghosts are easy
    df = res["df"]
    assert df["ghost_score"].between(0, 1).all()
    assert json.loads(df["reasons"].iloc[0])[0]["text"]
    assert "age_days" not in res["result"].shap_values.columns  # no leakage
    html = build(res, tmp_path / "site")
    assert html.exists() and "Ghost Job" in html.read_text()


def test_reasons_are_the_words_that_moved_the_score():
    import numpy as np
    import pandas as pd

    from ghostjobs.model import TextModel

    text = pd.Series(["future pipeline talent", "ship python services"] * 20)
    y, company = pd.Series([1, 0] * 20), pd.Series([f"co{i // 4}" for i in range(40)])
    m = TextModel(min_companies=2).fit(text, y, company)
    ghost, real, blank = (json.loads(r) for r in m.explain(pd.Series([text[0], text[1], ""])))
    assert {r["dir"] for r in ghost} == {"up"} and {r["dir"] for r in real} == {"down"}
    assert blank[0]["log_odds"] == 0
    # contributions are exact: with every word listed they add up to the model's log-odds
    X = m.vec.transform(text[:1])[:, m.keep]
    p = m.predict_proba(text[:1])[0, 1]
    assert np.isclose((X @ m.lr.coef_[0])[0] + m.lr.intercept_[0], np.log(p / (1 - p)))
