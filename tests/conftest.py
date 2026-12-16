"""Shared fixtures. Nothing here touches the network or needs an API key."""

from __future__ import annotations

import os

import pytest

# Keep the Hugging Face hub from making network calls during tests.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@pytest.fixture
def sample_html() -> str:
    return """
    <html><head><title>10-K</title></head><body>
    <div style="display:none"><ix:header>hidden facts 999</ix:header></div>
    <p>Cover page text for the registrant.</p>
    <p>PART I</p>
    <p>Item 1. Business</p>
    <p>The Company designs products and sells services worldwide.</p>
    <p>Item 1A. Risk Factors</p>
    <p>Adverse economic conditions could harm results.</p>
    <p>The risk discussion refers to Item 7 of this report for more detail.</p>
    <p>PART II</p>
    <p>Item 7. Management&#8217;s Discussion and Analysis</p>
    <table>
      <tr><td>Fiscal year</td><td>2026</td><td>2025</td></tr>
      <tr><td>Total net sales</td><td>$</td><td>478,834</td><td>$</td><td>416,161</td></tr>
      <tr><td>Net income</td><td>132,175</td><td>112,010</td></tr>
    </table>
    <p>Item 8. Financial Statements</p>
    <p>Notes to the consolidated financial statements follow.</p>
    </body></html>
    """
