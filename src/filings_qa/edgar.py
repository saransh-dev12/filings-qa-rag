"""SEC EDGAR client: filing discovery and document download.

Compliance notes (https://www.sec.gov/os/accessing-edgar-data):
* every request carries the User-Agent from ``SEC_USER_AGENT`` (name + contact);
* requests are throttled client-side to ``min_interval`` seconds apart (default 0.15 s,
  i.e. at most ~6.7 req/s, below the 10 req/s fair-access ceiling);
* 429 / 5xx responses are retried with exponential backoff.
Downloads are cached on disk, so re-running ingestion does not re-hit SEC.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{document}"


class EdgarError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilingRef:
    cik: int
    ticker: str
    company: str
    form: str
    accession: str
    filing_date: str
    report_date: str
    primary_document: str

    @property
    def accession_nodash(self) -> str:
        return self.accession.replace("-", "")

    @property
    def source_url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik, accession_nodash=self.accession_nodash, document=self.primary_document
        )


class EdgarClient:
    def __init__(
        self,
        user_agent: str,
        cache_dir: Path,
        min_interval: float = 0.15,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not user_agent:
            raise EdgarError("a User-Agent with contact details is required")
        self.cache_dir = cache_dir
        self.min_interval = min_interval
        self._sleep = sleep
        self._last_request = 0.0
        self._http = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=60.0,
            follow_redirects=True,
            transport=transport,
        )
        self.request_count = 0
        cache_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            self._sleep(wait)
        self._last_request = time.monotonic()

    def get(self, url: str, max_attempts: int = 5) -> httpx.Response:
        for attempt in range(1, max_attempts + 1):
            self._throttle()
            self.request_count += 1
            resp = self._http.get(url)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 403:
                raise EdgarError(
                    f"SEC returned 403 for {url}. Check SEC_USER_AGENT: it must name a contact."
                )
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                self._sleep(min(2**attempt, 30))
                continue
            raise EdgarError(f"GET {url} failed with HTTP {resp.status_code}")
        raise EdgarError(f"GET {url} failed after {max_attempts} attempts")

    def submissions(self, cik: int) -> dict:
        path = self.cache_dir / "submissions" / f"CIK{cik:010d}.json"
        if path.exists():
            return json.loads(path.read_text())
        data = self.get(SUBMISSIONS_URL.format(cik=cik)).json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data

    def list_filings(
        self, cik: int, forms: dict[str, int], since: str | None = None
    ) -> list[FilingRef]:
        """Most recent ``forms[form]`` filings of each form type, newest first."""
        sub = self.submissions(cik)
        recent = sub["filings"]["recent"]
        company = sub.get("name", "")
        tickers = sub.get("tickers") or [""]
        ticker = tickers[0].upper()
        picked: list[FilingRef] = []
        counts = dict.fromkeys(forms, 0)
        for i, form in enumerate(recent["form"]):
            if form not in forms or counts[form] >= forms[form]:
                continue
            filing_date = recent["filingDate"][i]
            if since and filing_date < since:
                continue
            counts[form] += 1
            picked.append(
                FilingRef(
                    cik=cik,
                    ticker=ticker,
                    company=company,
                    form=form,
                    accession=recent["accessionNumber"][i],
                    filing_date=filing_date,
                    report_date=recent["reportDate"][i] or "",
                    primary_document=recent["primaryDocument"][i],
                )
            )
        return picked

    def download(self, filing: FilingRef, raw_dir: Path) -> tuple[Path, str]:
        """Download the primary document into ``raw_dir``; returns (path, sha256)."""
        target_dir = raw_dir / f"{filing.cik:010d}" / filing.accession_nodash
        target = target_dir / filing.primary_document
        meta_path = target_dir / "meta.json"
        if target.exists() and meta_path.exists():
            digest = json.loads(meta_path.read_text())["sha256"]
            return target, digest
        body = self.get(filing.source_url).content
        digest = hashlib.sha256(body).hexdigest()
        target_dir.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        meta = asdict(filing) | {
            "source_url": filing.source_url,
            "sha256": digest,
            "bytes": len(body),
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        return target, digest
