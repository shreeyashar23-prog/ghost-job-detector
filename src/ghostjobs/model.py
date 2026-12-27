"""Train the ghost-likelihood model and explain every score.

* The published score is a TF-IDF + logistic regression on the wording of the
  posting. It beat the bigger models on companies it had never seen.
* Grouped cross-validation by company, so the score is tested on companies the
  model has never seen. That is the honest setting: a job seeker meets new
  companies all the time.
* Two challengers are trained on the same folds and reported next to it:
  LightGBM on structured day-one features plus the text score, and a logistic
  regression on the same inputs.
* The text model is linear, so each score splits exactly into one contribution
  per word. The biggest ones are the reasons shown for a posting. SHAP values
  show what the LightGBM challenger leans on.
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

    def explain(self, text: pd.Series, top: int = 3) -> pd.Series:
        """The words in each posting that moved its score most (coefficient x TF-IDF, in log-odds)."""
        X = self.vec.transform(text)[:, self.keep].tocsr()
        terms = np.asarray(self.vec.get_feature_names_out())[self.keep]
        coef = self.lr.coef_[0]
        out = []
        for r in range(X.shape[0]):
            row = slice(X.indptr[r], X.indptr[r + 1])
            cols = X.indices[row]
            contrib = X.data[row] * coef[cols]
            picked, used = [], set()
            for j in np.argsort(-np.abs(contrib)):
                words = set(terms[cols[j]].split())
                if words & used:  # "life" adds nothing after "life sciences"
                    continue
                used |= words
                c = float(contrib[j])
                picked.append({"text": f"says \u201c{terms[cols[j]]}\u201d", "dir": "up" if c > 0 else "down",
                               "log_odds": round(c, 3)})
                if len(picked) == top:
                    break
            out.append(json.dumps(picked or [{"text": "too little role-specific text to judge", "dir": "down",
                                              "log_odds": 0.0}]))
        return pd.Series(out, index=text.index)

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
    shap_values: pd.DataFrame
    importance: pd.DataFrame
    reasons: pd.Series
    top_terms: dict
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
    reasons = pd.Series(None, index=df.index, dtype=object)
    for tr, te in GroupKFold(n_splits=k).split(y, y, groups):
        itr, ite = y.index[tr], y.index[te]
        Xtr = df.loc[itr].copy()
        Xte = df.loc[ite].copy()
        Xtr["text_score"] = _text_oof(text[itr], y[itr], groups[itr], min(k, groups[itr].nunique()))
        fold_model = TextModel().fit(text[itr], y[itr], groups[itr])
        Xte["text_score"] = fold_model.predict_proba(text[ite])[:, 1]
        reasons[ite] = fold_model.explain(text[ite])  # explained by the model that scored it
        oof_txt[ite] = Xte["text_score"]
        Xtr, Xte = feature_matrix(Xtr), feature_matrix(Xte)
        oof_gbm[ite] = lgb.LGBMClassifier(**params).fit(Xtr, y[itr]).predict_proba(Xte)[:, 1]
        oof_lr[ite] = _baseline().fit(Xtr, y[itr]).predict_proba(Xte)[:, 1]

    # Labelled rows keep their out-of-fold score, so nothing is graded on data it
    # trained on. The rest are scored by a model fit on every labelled posting.
    tm = TextModel().fit(text[lab], y, groups)
    scores = pd.Series(np.nan, index=df.index)
    scores[y.index] = oof_txt
    if (~lab).any():
        scores[~lab] = tm.predict_proba(text[~lab])[:, 1]
        reasons[~lab] = tm.explain(text[~lab])

    # LightGBM challenger on all labelled rows, for the SHAP chart.
    df["text_score"] = scores
    X_all = feature_matrix(df)
    model = lgb.LGBMClassifier(**params).fit(X_all[lab], y)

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
        "score_model": "text_only",
        "text_only": _metrics(y, oof_txt),
        "lightgbm": _metrics(y, oof_gbm),
        "logistic_baseline": _metrics(y, oof_lr),
        "prior_only_pr_auc": round(float(y.mean()), 3),
    }
    return Result(metrics, scores, sv, imp, reasons, top_terms, model)

