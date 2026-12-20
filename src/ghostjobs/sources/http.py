"""A polite HTTP session: identifies itself, retries gently, and backs off."""
from __future__ import annotations

import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USER_AGENT = "ghost-job-detector/0.1 (open-source research project; +https://github.com/shreeyashar23-prog/ghost-job-detector)"
_session: requests.Session | None = None


def session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(total=3, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504),
                      respect_retry_after_header=True, allowed_methods=("GET",))
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        _session = s
    return _session


def get_json(url: str, *, params: dict | None = None, timeout: int = 30, pause: float = 1.0):
    """GET a JSON document. Returns None on 404 (unknown board). Sleeps ``pause`` after each call."""
    try:
        resp = session().get(url, params=params, timeout=timeout)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    finally:
        time.sleep(pause)
