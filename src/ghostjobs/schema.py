"""The normalized posting schema every source maps into."""
from __future__ import annotations

COLUMNS = [
    "source",          # greenhouse | lever | ashby
    "company",         # board slug, e.g. "stripe"
    "job_id",          # id inside the source
    "req_id",          # the underlying requisition, when the ATS exposes it (Greenhouse)
    "title",
    "department",
    "location",
    "remote",          # bool or None when unknown
    "employment_type",
    "posted_at",       # ISO timestamp the ATS says the job was first published
    "updated_at",      # ISO timestamp of the last edit/refresh, if the ATS exposes it
    "url",
    "description",     # plain text
    "salary_min",
    "salary_max",
    "salary_currency",
]


def empty_record() -> dict:
    return {c: None for c in COLUMNS}
