"""Adapters for public applicant-tracking-system (ATS) job board APIs.

Each adapter returns a list of dicts in the common schema defined in
``ghostjobs.schema.COLUMNS``.
"""
from .ashby import fetch_ashby
from .greenhouse import fetch_greenhouse
from .lever import fetch_lever

FETCHERS = {
    "greenhouse": fetch_greenhouse,
    "lever": fetch_lever,
    "ashby": fetch_ashby,
}

__all__ = ["FETCHERS", "fetch_ashby", "fetch_greenhouse", "fetch_lever"]
