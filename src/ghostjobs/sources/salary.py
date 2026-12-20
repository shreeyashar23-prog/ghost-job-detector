"""Pull a pay range out of free text when the ATS does not give one as data."""
from __future__ import annotations

import re

_RANGE = re.compile(
    r"(?P<cur>[$€£]|USD|CAD|EUR|GBP)\s?(?P<lo>\d{2,3}(?:[,.]\d{3})+|\d{2,3}\s?[kK])"
    r"\s*(?:-|–|—|to)\s*(?:[$€£]|USD|CAD|EUR|GBP)?\s?(?P<hi>\d{2,3}(?:[,.]\d{3})+|\d{2,3}\s?[kK])"
)
_CUR = {"$": "USD", "€": "EUR", "£": "GBP"}


def _num(s: str) -> float:
    s = s.replace(" ", "")
    if s[-1] in "kK":
        return float(s[:-1]) * 1000
    return float(re.sub(r"[,.]", "", s))


def extract_salary(text: str) -> tuple[float | None, float | None, str | None]:
    """Return (min, max, currency) for the first annual-looking range in ``text``."""
    for m in _RANGE.finditer(text or ""):
        lo, hi = _num(m["lo"]), _num(m["hi"])
        if lo > hi:
            lo, hi = hi, lo
        if 15_000 <= lo <= 2_000_000 and hi <= 3_000_000:
            cur = _CUR.get(m["cur"], m["cur"])
            return lo, hi, cur
    return None, None, None
