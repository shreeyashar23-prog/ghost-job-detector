"""Feature engineering. Everything here is knowable on the day a posting goes live.

That is deliberate: the label (see ``labels.py``) is built from how long a posting
stays up, so any feature that depends on age would leak the answer. The model
has to spot a likely ghost job from the posting itself and the company's
board, which is the useful question for a job seeker.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .text import normalize

# Phrases that admit there is no specific open role. Kept deliberately tight:
# a first, looser version matched "always looking for ways to improve" and
# "the broadest talent pool possible" in company boilerplate (see README).
EVERGREEN = [
    r"(join|joining) our talent (pool|community|network|pipeline)",
    r"talent (community|pipeline) (posting|role|requisition)",
    r"(consider|considered) (you )?for future (opportunit|openings|roles|positions)",
    r"future (opportunities|openings) (that|which|as they)",
    r"always (looking|on the lookout) for (talented|great|exceptional|amazing|top) (people|candidates|individuals|talent)",
    r"general (application|interest)",
    r"(not|no) (a |an )?(current|specific|immediate|active) (opening|vacanc|role|position)",
    r"(this|is an?) (role|posting|position|requisition) is (an )?evergreen",
    r"evergreen (role|posting|position|requisition|req)",
    r"express(ion)? of interest",
    r"don.t see (a|the) (role|position|job)",
    r"keep (your|you).{0,25}(on file|in mind)",
    r"as (positions|roles|opportunities) (become available|open up)",
    r"pipeline (role|requisition|posting)",
]
_EVERGREEN = re.compile("|".join(EVERGREEN), re.I)

BUZZ = ["fast-paced", "rockstar", "ninja", "self-starter", "wear many hats", "dynamic",
        "passionate", "synergy", "go-getter", "hit the ground running", "work hard play hard",
        "family", "thrive in ambiguity", "world-class", "best-in-class"]
_BUZZ = re.compile("|".join(re.escape(b) for b in BUZZ), re.I)

_CONCRETE = re.compile(
    r"\b(python|sql|java|go|golang|rust|typescript|react|kubernetes|aws|gcp|azure|spark|"
    r"terraform|excel|salesforce|tableau|figma|pytorch|tensorflow|kafka|postgres|snowflake|"
    r"dbt|airflow|c\+\+|swift|kotlin|docker|graphql|node|ruby|scala|looker|hubspot|jira)\b", re.I)
_YEARS = re.compile(r"(\d{1,2})\+?\s*(?:-\s*\d{1,2}\s*)?years", re.I)
_TEAM = re.compile(r"\b(you.ll report to|reporting to|report(s)? directly to|hiring manager|"
                   r"on the [a-z ]{2,30} team|join (our|the) [a-z ]{2,30} team)\b", re.I)
_FIRST90 = re.compile(r"\b(first (30|60|90|six months|year)|in your first|day one|"
                      r"what you.ll (do|work on)|you will (own|build|lead|ship))\b", re.I)

SENIORITY = [
    ("intern", r"\bintern|co-?op\b"),
    ("junior", r"\b(junior|jr|associate|entry|new grad|graduate)\b"),
    ("senior", r"\b(senior|sr)\b"),
    ("staff", r"\b(staff|principal|distinguished|lead)\b"),
    ("manager", r"\b(manager|head of|director|vp|vice president|chief)\b"),
]
FAMILIES = [
    ("engineering", r"engineer|developer|sre|devops|architect|programmer"),
    ("data", r"data|analyst|analytics|machine learning|ml |scientist|ai "),
    ("product_design", r"product manager|designer|design|ux|ui|research"),
    ("sales", r"sales|account executive|account manager|business development|bdr|sdr|partnership"),
    ("marketing", r"marketing|growth|brand|content|communications|pr "),
    ("ops_support", r"operations|support|success|customer|recruit|people|hr |talent|finance|legal|accountant"),
]


def _seniority(t: str) -> str:
    for name, pat in SENIORITY:
        if re.search(pat, t):
            return name
    return "mid"


def _family(t: str) -> str:
    t = f" {t} "
    for name, pat in FAMILIES:
        if re.search(pat, t):
            return name
    return "other"


NUMERIC = [
    "desc_words", "evergreen_hits", "buzz_per_1k", "concrete_skills", "years_required",
    "mentions_team", "mentions_outcomes", "has_salary", "salary_spread", "salary_mid_k",
    "title_words", "title_count", "cluster_size", "n_locations_for_title",
    "company_open_roles", "company_dept_share", "company_salary_rate", "company_dup_rate",
    "remote_flag", "posted_date_known", "boilerplate_share", "posts_per_req", "text_score",
]
# "source" (which ATS) is left out on purpose: each platform defines "published"
# a little differently, so it would teach the model a data artifact.
CATEGORICAL = ["seniority", "family"]


BOILERPLATE_SHARE = 0.25  # a line on >=25% of a company's postings is boilerplate


def strip_boilerplate(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Remove lines a company repeats across its postings (About us, EEO, benefits).

    Returns (role-specific text, share of the original text that was boilerplate).
    Without this, "Airbnb works with the broadest talent pool possible" in the EEO
    footer would flag every Airbnb posting as an evergreen ghost.
    """
    lines = df["description"].fillna("").str.split("\n")
    unique_txt, share = {}, {}
    for _, idx in df.groupby("company").groups.items():
        sub = lines.loc[idx]
        norm = sub.map(lambda ls: {normalize(l) for l in ls if len(l) > 30})
        counts: dict[str, int] = {}
        for st in norm:
            for l in st:
                counts[l] = counts.get(l, 0) + 1
        cut = max(3, BOILERPLATE_SHARE * len(sub)) if len(sub) >= 8 else float("inf")
        boiler = {l for l, c in counts.items() if c >= cut}
        for i, ls in sub.items():
            keep = [l for l in ls if normalize(l) not in boiler]
            total = sum(len(l) for l in ls) or 1
            unique_txt[i] = "\n".join(keep)
            share[i] = 1 - sum(len(l) for l in keep) / total
    return pd.Series(unique_txt), pd.Series(share)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    desc, df["boilerplate_share"] = strip_boilerplate(df)
    df["role_text"] = desc
    words = desc.str.split().str.len().fillna(0)
    df["desc_words"] = words
    df["evergreen_hits"] = (desc + " " + df["title"].fillna("")).map(lambda s: len(_EVERGREEN.findall(s)))
    df["buzz_per_1k"] = desc.map(lambda s: len(_BUZZ.findall(s))) / np.maximum(words, 1) * 1000
    df["concrete_skills"] = desc.map(lambda s: len({m.lower() for m in _CONCRETE.findall(s)}))
    yrs = desc.map(lambda s: [int(x) for x in _YEARS.findall(s) if int(x) <= 25])
    df["years_required"] = yrs.map(lambda v: min(v) if v else np.nan)
    df["mentions_team"] = desc.map(lambda s: bool(_TEAM.search(s))).astype(int)
    df["mentions_outcomes"] = desc.map(lambda s: bool(_FIRST90.search(s))).astype(int)

    df["has_salary"] = df["salary_min"].notna().astype(int)
    lo, hi = pd.to_numeric(df["salary_min"], errors="coerce"), pd.to_numeric(df["salary_max"], errors="coerce")
    df["salary_spread"] = (hi - lo) / ((hi + lo) / 2)
    df["salary_mid_k"] = (hi + lo) / 2 / 1000

    nt = df["title"].fillna("").map(normalize)
    df["title_words"] = nt.str.split().str.len()
    df["seniority"] = nt.map(_seniority)
    df["family"] = nt.map(_family)
    df["remote_flag"] = df["remote"].map({True: 1, False: 0}).astype("float")
    df["posted_date_known"] = df["posted_date_known"].astype(int)

    # Company-level context, computed on postings open at the snapshot so it is
    # available on day one. Nothing here uses posting age.
    grp = df.groupby("company")
    df["company_open_roles"] = grp["job_key"].transform("count")
    dept = df["department"].fillna("?")
    df["company_dept_share"] = df.groupby(["company", dept])["job_key"].transform("count") / df["company_open_roles"]
    df["company_salary_rate"] = grp["has_salary"].transform("mean")
    df["company_dup_rate"] = grp["title_count"].transform(lambda s: (s > 1).mean())
    df["n_locations_for_title"] = df.groupby(["company", nt])["location"].transform("nunique")
    req = df["req_id"] if "req_id" in df else pd.Series(None, index=df.index)
    df["posts_per_req"] = df.groupby(req.fillna(df["job_key"]))["job_key"].transform("count")

    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[NUMERIC + CATEGORICAL]
