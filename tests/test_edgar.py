import json

import httpx
import pytest

from filings_qa.config import ConfigError, Settings
from filings_qa.edgar import EdgarClient, EdgarError

SUBMISSIONS = {
    "name": "Example Corp",
    "tickers": ["EXMP"],
    "filings": {
        "recent": {
            "form": ["10-Q", "8-K", "10-K", "10-K", "10-K"],
            "accessionNumber": [
                "0000000001-26-000001",
                "0000000001-26-000002",
                "0000000001-25-000003",
                "0000000001-24-000004",
                "0000000001-23-000005",
            ],
            "filingDate": ["2026-07-30", "2026-07-01", "2026-02-01", "2025-02-01", "2024-02-01"],
            "reportDate": ["2026-06-30", "", "2025-12-31", "2024-12-31", "2023-12-31"],
            "primaryDocument": ["q.htm", "e.htm", "k25.htm", "k24.htm", "k23.htm"],
        }
    },
}


def _client(handler, tmp_path, sleeps=None):
    return EdgarClient(
        "test-agent contact@example.com",
        cache_dir=tmp_path,
        transport=httpx.MockTransport(handler),
        sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
    )


def test_settings_require_a_contact_in_user_agent(monkeypatch):
    for bad in (None, "", "bare-name-without-contact"):
        with pytest.raises(ConfigError):
            Settings(sec_user_agent=bad).require_sec_user_agent()
    assert Settings(sec_user_agent="Jane Doe jane@example.org").require_sec_user_agent()


def test_list_filings_picks_newest_n_per_form(tmp_path):
    def handler(request):
        return httpx.Response(200, json=SUBMISSIONS)

    with _client(handler, tmp_path) as client:
        refs = client.list_filings(1, {"10-K": 2, "10-Q": 1})
    assert [(r.form, r.filing_date) for r in refs] == [
        ("10-Q", "2026-07-30"),
        ("10-K", "2026-02-01"),
        ("10-K", "2025-02-01"),
    ]
    assert refs[0].ticker == "EXMP"
    assert refs[1].source_url.endswith("/000000000125000003/k25.htm")


def test_throttle_spaces_requests(tmp_path):
    sleeps = []

    def handler(request):
        return httpx.Response(200, json={})

    client = EdgarClient(
        "ua contact@example.com",
        cache_dir=tmp_path,
        min_interval=0.5,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
    )
    client.get("https://www.sec.gov/a")
    client.get("https://www.sec.gov/b")
    client.close()
    assert sleeps, "second request must wait for the throttle interval"
    assert 0 < sleeps[-1] <= 0.5


def test_403_explains_the_user_agent_problem(tmp_path):
    client = _client(lambda r: httpx.Response(403), tmp_path)
    with pytest.raises(EdgarError, match="SEC_USER_AGENT"):
        client.get("https://www.sec.gov/x")


def test_retries_transient_errors_then_succeeds(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, json={"ok": 1})

    client = _client(handler, tmp_path)
    assert client.get("https://data.sec.gov/x").json() == {"ok": 1}
    assert calls["n"] == 3


def test_download_is_cached_and_hashed(tmp_path):
    body = b"<html><body>10-K text</body></html>"
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, content=body)

    client = _client(handler, tmp_path / "cache")
    ref = client.list_filings  # noqa: F841 (ensure attribute exists)
    from filings_qa.edgar import FilingRef

    filing = FilingRef(
        cik=1,
        ticker="EXMP",
        company="Example",
        form="10-K",
        accession="0000000001-25-000003",
        filing_date="2025-02-01",
        report_date="2024-12-31",
        primary_document="k25.htm",
    )
    raw = tmp_path / "raw"
    path, digest = client.download(filing, raw)
    path2, digest2 = client.download(filing, raw)
    assert path.read_bytes() == body and path == path2 and digest == digest2
    assert calls["n"] == 1
    assert json.loads((path.parent / "meta.json").read_text())["sha256"] == digest
