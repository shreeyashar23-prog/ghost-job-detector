from ghostjobs.sources.ashby import parse_ashby
from ghostjobs.sources.greenhouse import parse_greenhouse
from ghostjobs.sources.lever import parse_lever
from ghostjobs.sources.salary import extract_salary
from ghostjobs.text import html_to_text


def test_greenhouse_double_escaped_html():
    payload = {"jobs": [{
        "id": 1, "title": " Data Engineer ", "updated_at": "2026-12-01T00:00:00-05:00",
        "first_published": "2026-06-01T00:00:00-05:00", "location": {"name": "Remote - US"},
        "absolute_url": "https://x", "departments": [{"name": "Data"}],
        "content": "&lt;p&gt;Pay: $120,000 - $150,000&lt;/p&gt;&lt;ul&gt;&lt;li&gt;SQL&lt;/li&gt;&lt;/ul&gt;",
    }]}
    (r,) = parse_greenhouse("acme", payload)
    assert r["title"] == "Data Engineer"
    assert r["remote"] is True
    assert r["posted_at"].startswith("2026-06-01")
    assert "<" not in r["description"] and "SQL" in r["description"]
    assert (r["salary_min"], r["salary_max"], r["salary_currency"]) == (120000, 150000, "USD")


def test_lever_ms_timestamp_and_salary_range():
    payload = [{"id": "abc", "text": "AE", "createdAt": 1767225600000, "workplaceType": "onsite",
                "categories": {"location": "Toronto", "team": "Sales", "commitment": "Full-time"},
                "descriptionPlain": "Sell things", "lists": [{"text": "You", "content": "<li>Go</li>"}],
                "salaryRange": {"min": 90000, "max": 110000, "currency": "CAD"}}]
    (r,) = parse_lever("acme", payload)
    assert r["posted_at"].startswith("2026-01-01")
    assert r["remote"] is False
    assert r["salary_currency"] == "CAD"
    assert "Go" in r["description"]


def test_ashby_skips_unlisted_and_reads_comp():
    payload = {"jobs": [
        {"id": "1", "title": "PM", "isListed": True, "publishedAt": "2026-10-01T00:00:00Z",
         "isRemote": True, "descriptionPlain": "Build", "compensation": {"summaryComponents": [
             {"compensationType": "Salary", "minValue": 150000, "maxValue": 200000, "currencyCode": "USD"}]}},
        {"id": "2", "title": "Hidden", "isListed": False},
    ]}
    rows = parse_ashby("acme", payload)
    assert [r["job_id"] for r in rows] == ["1"]
    assert rows[0]["salary_max"] == 200000


def test_salary_parser_handles_k_and_rejects_hourly():
    assert extract_salary("range is $140k – $180k base")[:2] == (140000, 180000)
    assert extract_salary("$25 - $30 per hour") == (None, None, None)
    assert extract_salary("€60.000 to €75.000") == (60000, 75000, "EUR")


def test_html_to_text_plain_passthrough():
    assert html_to_text("hello  world") == "hello world"
    assert html_to_text(None) == ""
