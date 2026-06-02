"""Tests for the web tools: SSRF guard, domain policy, parsing (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_agent.config import AgentConfig
from local_agent.tools import ToolContext
from local_agent.tools.web import (
    WebFetchTool,
    _domain_of,
    _host_blocked,
    _matches,
    extract_text,
    parse_ddg_html,
)


def _ctx(policy: str = "denylist") -> ToolContext:
    cfg = AgentConfig()
    cfg.tools.web.domain_policy = policy
    return ToolContext(session_id="t", cwd=Path("."), config=cfg, conn=None)


def test_domain_of() -> None:
    assert _domain_of("https://Example.com/path?q=1") == "example.com"


def test_matches_suffix() -> None:
    assert _matches("en.wikipedia.org", ["wikipedia.org"]) is True
    assert _matches("notwikipedia.org", ["wikipedia.org"]) is False
    assert _matches("wikipedia.org", ["wikipedia.org"]) is True


@pytest.mark.asyncio
async def test_ssrf_blocks_localhost_and_private() -> None:
    cfg = AgentConfig().tools.web
    assert await _host_blocked("localhost", cfg) is True
    assert await _host_blocked("127.0.0.1", cfg) is True
    assert await _host_blocked("10.0.0.5", cfg) is True
    assert await _host_blocked("192.168.1.1", cfg) is True
    # A public IP literal should not be blocked (no DNS needed).
    assert await _host_blocked("8.8.8.8", cfg) is False


@pytest.mark.asyncio
async def test_fetch_refuses_non_http_scheme() -> None:
    res = await WebFetchTool().run({"url": "file:///etc/passwd"}, _ctx())
    assert res.is_error
    assert "http" in res.content.lower()


@pytest.mark.asyncio
async def test_fetch_blocks_localhost_via_ssrf() -> None:
    # denylist policy allows the domain check to pass, so the SSRF guard is what
    # must stop a localhost fetch.
    res = await WebFetchTool().run({"url": "http://127.0.0.1:8080/admin"}, _ctx("denylist"))
    assert res.is_error
    assert "ssrf" in res.content.lower() or "private" in res.content.lower()


@pytest.mark.asyncio
async def test_allowlist_blocks_unlisted_domain() -> None:
    ctx = _ctx("allowlist")  # empty allowlist -> nothing allowed
    res = await WebFetchTool().run({"url": "https://example.com"}, ctx)
    assert res.is_error
    assert "not permitted" in res.content.lower()


def test_parse_ddg_html() -> None:
    html = """
    <div class="result">
      <a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage">Example Title</a>
      <div class="result__snippet">A snippet here</div>
    </div>
    """
    results = parse_ddg_html(html, 5)
    assert len(results) == 1
    assert results[0]["title"] == "Example Title"
    assert results[0]["url"] == "https://example.com/page"
    assert "snippet" in results[0]["snippet"].lower()


def test_extract_text_strips_scripts() -> None:
    html = "<html><body><script>bad()</script><p>Hello</p><style>x{}</style></body></html>"
    text = extract_text(html)
    assert "Hello" in text
    assert "bad()" not in text
