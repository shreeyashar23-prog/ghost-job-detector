"""Lever Postings API (public, no auth).

Docs: https://github.com/lever/postings-api
"""
from __future__ import annotations

from datetime import datetime, timezone

from ..schema import empty_record
from .http import get_json
from .salary import extract_salary

BASE = "https://api.lever.co/v0/postings/{company}"


def _ms_to_iso(ms) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).isoformat()


def parse_lever(company: str, payload: list) -> list[dict]:
    out = []
    for j in payload or []:
        r = empty_record()
        cats = j.get("categories") or {}
        parts = [j.get("descriptionPlain") or ""]
        for block in j.get("lists") or []:
            parts.append(block.get("text") or "")
            parts.append(_strip(block.get("content") or ""))
        parts.append(j.get("additionalPlain") or "")
        desc = "\n".join(p for p in parts if p).strip()
        sal = j.get("salaryRange") or {}
        lo, hi, cur = sal.get("min"), sal.get("max"), sal.get("currency")
        if lo is None:
            lo, hi, cur = extract_salary(desc)
        wt = (j.get("workplaceType") or "").lower()
        loc = cats.get("location") or ""
        r.update(
            source="lever",
            company=company,
            job_id=str(j.get("id")),
            title=(j.get("text") or "").strip(),
            department=cats.get("department") or cats.get("team"),
            location=loc,
            remote=(wt == "remote") or ("remote" in loc.lower()) if (wt or loc) else None,
            employment_type=cats.get("commitment"),
            posted_at=_ms_to_iso(j.get("createdAt")),
            updated_at=None,
            url=j.get("hostedUrl"),
            description=desc,
            salary_min=lo,
            salary_max=hi,
            salary_currency=cur,
        )
        out.append(r)
    return out


def _strip(s: str) -> str:
    from ..text import html_to_text

    return html_to_text(s)


def fetch_lever(company: str) -> list[dict]:
    payload = get_json(BASE.format(company=company), params={"mode": "json"})
    return parse_lever(company, payload) if payload else []
