"""Greenhouse Job Board API (public, no auth).

Docs: https://developers.greenhouse.io/job-board.html
"""
from __future__ import annotations

from ..schema import empty_record
from ..text import html_to_text
from .http import get_json
from .salary import extract_salary

BASE = "https://boards-api.greenhouse.io/v1/boards/{board}/jobs"


def parse_greenhouse(board: str, payload: dict) -> list[dict]:
    out = []
    for j in (payload or {}).get("jobs", []):
        r = empty_record()
        desc = html_to_text(j.get("content"))
        loc = (j.get("location") or {}).get("name") or ""
        depts = j.get("departments") or []
        lo, hi, cur = extract_salary(desc)
        r.update(
            source="greenhouse",
            company=board,
            job_id=str(j.get("id")),
            # One requisition can be advertised as many separate posts (cities, variants).
            req_id=str(j["internal_job_id"]) if j.get("internal_job_id") else None,
            title=(j.get("title") or "").strip(),
            department=depts[0]["name"] if depts else None,
            location=loc,
            remote=("remote" in loc.lower()) if loc else None,
            posted_at=j.get("first_published") or j.get("updated_at"),
            updated_at=j.get("updated_at"),
            url=j.get("absolute_url"),
            description=desc,
            salary_min=lo,
            salary_max=hi,
            salary_currency=cur,
        )
        out.append(r)
    return out


def fetch_greenhouse(board: str) -> list[dict]:
    payload = get_json(BASE.format(board=board), params={"content": "true"})
    return parse_greenhouse(board, payload) if payload else []
