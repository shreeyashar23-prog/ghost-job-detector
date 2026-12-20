"""Ashby public Job Posting API (no auth).

Docs: https://developers.ashbyhq.com/docs/public-job-posting-api
"""
from __future__ import annotations

from ..schema import empty_record
from .http import get_json
from .salary import extract_salary

BASE = "https://api.ashbyhq.com/posting-api/job-board/{org}"


def _comp(j: dict) -> tuple[float | None, float | None, str | None]:
    comp = j.get("compensation") or {}
    for tier in comp.get("summaryComponents") or []:
        if (tier.get("compensationType") or "").lower() == "salary":
            return tier.get("minValue"), tier.get("maxValue"), tier.get("currencyCode")
    return None, None, None


def parse_ashby(org: str, payload: dict) -> list[dict]:
    out = []
    for j in (payload or {}).get("jobs", []):
        if j.get("isListed") is False:
            continue
        r = empty_record()
        desc = (j.get("descriptionPlain") or "").strip()
        lo, hi, cur = _comp(j)
        if lo is None:
            lo, hi, cur = extract_salary(desc)
        r.update(
            source="ashby",
            company=org,
            job_id=str(j.get("id")),
            title=(j.get("title") or "").strip(),
            department=j.get("department") or j.get("team"),
            location=j.get("location") or "",
            remote=j.get("isRemote"),
            employment_type=j.get("employmentType"),
            posted_at=j.get("publishedAt"),
            updated_at=None,
            url=j.get("jobUrl"),
            description=desc,
            salary_min=lo,
            salary_max=hi,
            salary_currency=cur,
        )
        out.append(r)
    return out


def fetch_ashby(org: str) -> list[dict]:
    payload = get_json(BASE.format(org=org), params={"includeCompensation": "true"})
    return parse_ashby(org, payload) if payload else []
