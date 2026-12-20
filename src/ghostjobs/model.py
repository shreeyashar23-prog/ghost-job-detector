"""Train the ghost-likelihood model and explain every score with SHAP.

* Gradient-boosted trees (LightGBM) on day-one features only.
* Grouped cross-validation by company, so the score is tested on companies the
  model has never seen. That is the honest setting: a job seeker meets new
  companies all the time.
* A logistic-regression baseline, to show the trees earn their keep.
* SHAP values turn each score into its top reasons in plain English.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL, NUMERIC, feature_matrix

PARAMS = dict(
    n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    verbose=-1, random_state=7,
)

LABELS = {
    "desc_words": "description length",
    "evergreen_hits": "'talent pool' / evergreen wording",
    "buzz_per_1k": "buzzword density",
    "concrete_skills": "named tools and skills",
    "years_required": "years of experience asked",
    "mentions_team": "names the team or manager",
    "mentions_outcomes": "describes concrete first-90-day work",
    "has_salary": "pay range posted",
    "salary_spread": "width of pay range",
    "salary_mid_k": "pay level",
    "title_words": "title length",
    "title_count": "copies of this title open at the company",
    "cluster_size": "near-identical postings",
    "n_locations_for_title": "locations the same title is posted in",
    "company_open_roles": "company's total open roles",
    "company_dept_share": "share of company roles in this department",
    "company_salary_rate": "company posts pay ranges",
    "company_dup_rate": "company's duplicate-posting rate",
    "remote_flag": "remote role",
    "posted_date_known": "publish date exposed",
    "boilerplate_share": "share of text that is company boilerplate",
    "posts_per_req": "posts sharing one requisition",
    "text_score": "wording resembles stale postings",
    "seniority": "seniority",
    "family": "job family",
}


def _text(df: pd.DataFrame) -> pd.Series:
    # Title repeated so it carries weight next to a long description.
    t = df["title"].fillna("")
    text = t + " . " + t + " . " + t + " . " + df["role_text"].fillna("")
    # A company's own name says who posted, not how; drop it from its own postings.
    out = text.copy()
    for co, idx in df.groupby("company").groups.items():
        name = re.sub(r"(jobs|careers|corp|inc|hq)$", "", co)
        out[idx] = text[idx].str.replace(rf"\b{re.escape(name)}\w*", " ", case=False, regex=True)
    return out


class TextModel:
    """TF-IDF + logistic regression that only keeps words used by several companies.

    Left alone, the text model learns company names ("veeva", "snowflake") and
    house phrases, which says nothing about a company it has not seen. Keeping
    only terms that show up at ``min_companies`` or more companies forces it to
    learn how ghost-like postings are *written*, not who wrote them.
    """

    def __init__(self, min_companies: int = 8):
        self.min_companies = min_companies

    def fit(self, text: pd.Series, y: pd.Series, company: pd.Series) -> "TextModel":
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.5, max_features=60000,
                                   sublinear_tf=True, stop_words="english",
                                   token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z+#]+\b")  # words only, no numbers
        Xt = self.vec.fit_transform(text)
        codes = pd.factorize(company)[0]
        seen = np.zeros(Xt.shape[1], dtype=int)
        for c in np.unique(codes):
            seen += (Xt[codes == c].getnnz(axis=0) > 0)
        need = min(self.min_companies, max(2, len(np.unique(codes)) // 3))
        self.keep = np.flatnonzero(seen >= need)
        self.lr = LogisticRegression(max_iter=2000).fit(Xt[:, self.keep], y)
        return self

    def predict_proba(self, text: pd.Series) -> np.ndarray:
        return self.lr.predict_proba(self.vec.transform(text)[:, self.keep])

    def top_terms(self, n: int = 15) -> dict:
        terms = np.asarray(self.vec.get_feature_names_out())[self.keep]
        coef = self.lr.coef_[0]
        order = np.argsort(coef)
        pick = lambda ix: [[str(terms[i]), round(float(coef[i]), 3)] for i in ix]
        return {"ghost": pick(order[::-1][:n]), "real": pick(order[:n])}


def _text_oof(text: pd.Series, y: pd.Series, groups: pd.Series, k: int) -> pd.Series:
    """Out-of-fold text scores, so the tree model never sees a text score fit on its own label."""
    out = pd.Series(np.nan, index=text.index)
    for tr, te in GroupKFold(n_splits=k).split(text, y, groups):
        m = TextModel().fit(text.iloc[tr], y.iloc[tr], groups.iloc[tr])
        out.iloc[te] = m.predict_proba(text.iloc[te])[:, 1]
    return out


@dataclass
class Result:
    metrics: dict
    scores: pd.Series
    oof: pd.Series
    shap_values: pd.DataFrame
    importance: pd.DataFrame
    reasons: pd.Series
    top_terms: dict
    text_score: pd.Series
    model: lgb.LGBMClassifier = field(repr=False)


def _baseline():
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return make_pipeline(pre, LogisticRegression(max_iter=2000))


def _metrics(y, p) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 3),
        "pr_auc": round(float(average_precision_score(y, p)), 3),
        "brier": round(float(brier_score_loss(y, p)), 3),
    }


def train(df: pd.DataFrame, n_splits: int = 5) -> Result:
    df = df.copy()
    df["text_score"] = np.nan
    lab = df["ghost_label"].notna()
    y, groups = df.loc[lab, "ghost_label"].astype(int), df.loc[lab, "company"]
    text = _text(df)
    k = min(n_splits, groups.nunique())
    params = PARAMS | {"min_child_samples": int(min(PARAMS["min_child_samples"], max(5, len(y) // 20)))}

    # Outer grouped CV. Inside each training fold the text score is itself
    # out-of-fold, then refit on the whole fold to score the held-out companies.
    oof_gbm = pd.Series(np.nan, index=y.index)
    oof_lr = pd.Series(np.nan, index=y.index)
    oof_txt = pd.Series(np.nan, index=y.index)
    for tr, te in GroupKFold(n_splits=k).split(y, y, groups):
        itr, ite = y.index[tr], y.index[te]
        Xtr = df.loc[itr].copy()
        Xte = df.loc[ite].copy()
        Xtr["text_score"] = _text_oof(text[itr], y[itr], groups[itr], min(k, groups[itr].nunique()))
        Xte["text_score"] = TextModel().fit(text[itr], y[itr], groups[itr]).predict_proba(text[ite])[:, 1]
        oof_txt[ite] = Xte["text_score"]
        Xtr, Xte = feature_matrix(Xtr), feature_matrix(Xte)
        oof_gbm[ite] = lgb.LGBMClassifier(**params).fit(Xtr, y[itr]).predict_proba(Xte)[:, 1]
        oof_lr[ite] = _baseline().fit(Xtr, y[itr]).predict_proba(Xte)[:, 1]

    # Final models: text score out-of-fold for labelled rows, full fit for the rest.
    df.loc[lab, "text_score"] = _text_oof(text[lab], y, groups, k)
    tm = TextModel().fit(text[lab], y, groups)
    if (~lab).any():
        df.loc[~lab, "text_score"] = tm.predict_proba(text[~lab])[:, 1]
    X_all = feature_matrix(df)
    X = X_all[lab]
    model = lgb.LGBMClassifier(**params).fit(X, y)
    scores = pd.Series(model.predict_proba(X_all)[:, 1], index=X_all.index)
    # Labelled rows get their out-of-fold score, so nothing is graded on data it trained on.
    scores[oof_gbm.index] = oof_gbm

    top_terms = tm.top_terms()

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_all)
    if isinstance(sv, list):
        sv = sv[1]
    sv = pd.DataFrame(sv, index=X_all.index, columns=X_all.columns)
    imp = (sv.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")
           .to_frame().assign(label=lambda d: d.index.map(LABELS)))

    metrics = {
        "n_postings": int(len(df)),
        "n_labelled": int(lab.sum()),
        "positive_rate": round(float(y.mean()), 3),
        "cv": f"GroupKFold by company, k={k}",
        "lightgbm": _metrics(y, oof_gbm),
        "logistic_baseline": _metrics(y, oof_lr),
        "text_only": _metrics(y, oof_txt),
        "prior_only_pr_auc": round(float(y.mean()), 3),
    }
    reasons = explain_rows(X_all, sv)
    return Result(metrics, scores, oof_gbm, sv, imp, reasons, top_terms, df["text_score"], model)


def _describe(feat: str, val, contrib: float) -> str:
    name = LABELS.get(feat, feat)
    up = contrib > 0
    if feat in CATEGORICAL:
        return f"{name}: {val}"
    if pd.isna(val):
        return f"{name}: not stated"
    if feat in {"has_salary", "mentions_team", "mentions_outcomes", "remote_flag", "posted_date_known"}:
        return f"{name}: {'yes' if val else 'no'}"
    if feat in {"salary_spread", "company_salary_rate", "company_dup_rate", "company_dept_share"}:
        return f"{name}: {val:.0%}"
    v = f"{val:,.0f}" if abs(val) >= 10 else f"{val:,.1f}".rstrip("0").rstrip(".")
    return f"{name}: {v}"


def explain_rows(X: pd.DataFrame, sv: pd.DataFrame, top: int = 3) -> pd.Series:
    vals = sv.to_numpy()
    order = np.argsort(-np.abs(vals), axis=1)[:, :top]
    cols = sv.columns.to_numpy()
    out = []
    for r, i in enumerate(X.index):
        out.append(json.dumps([
            {"text": _describe(f, X.at[i, f], vals[r, j]), "dir": "up" if vals[r, j] > 0 else "down",
             "shap": round(float(vals[r, j]), 3)}
            for j, f in zip(order[r], cols[order[r]])
        ]))
    return pd.Series(out, index=X.index)
