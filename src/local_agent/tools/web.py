"""Guardrailed web tools: search (DuckDuckGo) and fetch.

Guardrails:
- SSRF protection: requests that resolve to loopback/private/link-local/reserved
  addresses are refused, and redirects are followed manually with the same check
  on every hop.
- Domain policy: "ask" prompts in Zed for permission per new domain (caching the
  approval for the session), "allowlist" permits only configured domains, and
  "denylist" permits everything except configured domains.
- Only http/https URLs are allowed, with a timeout and a content-size cap.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from ..config import WebToolConfig
from .base import Tool, ToolContext, ToolResult

log = logging.getLogger("local_agent.tools.web")


def _domain_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def _matches(host: str, patterns: list[str]) -> bool:
    host = host.lower()
    for p in patterns:
        p = p.lower().lstrip(".")
        if host == p or host.endswith("." + p):
            return True
    return False


def _name_looks_local(host: str) -> bool:
    host = host.lower()
    return host in ("localhost",) or host.endswith(".localhost")


async def _resolves_to_blocked_ip(host: str) -> bool:
    """True if any DNS resolution of host is a non-public address."""
    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, host, None)
    except socket.gaierror:
        return False  # let the request fail normally if it can't resolve
    for info in infos:
        ip = info[4][0]
        try:
            addr = ipaddress.ip_address(ip.split("%")[0])
        except ValueError:
            continue
        if (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_reserved
            or addr.is_multicast
            or addr.is_unspecified
        ):
            return True
    return False


async def _host_blocked(host: str, cfg: WebToolConfig) -> bool:
    if not host:
        return True
    if not cfg.block_private_addresses:
        return False
    if _name_looks_local(host):
        return True
    return await _resolves_to_blocked_ip(host)


def parse_ddg_html(html: str, max_results: int) -> list[dict[str, str]]:
    """Parse DuckDuckGo HTML results into title/url/snippet dicts."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    results: list[dict[str, str]] = []
    for result in soup.select(".result"):
        link = result.select_one("a.result__a")
        if not link:
            continue
        href = link.get("href", "")
        # DuckDuckGo wraps targets in a redirect with the real URL in `uddg`.
        parsed = urlparse(href)
        target = parse_qs(parsed.query).get("uddg", [href])[0]
        snippet_el = result.select_one(".result__snippet")
        results.append(
            {
                "title": link.get_text(" ", strip=True),
                "url": target,
                "snippet": snippet_el.get_text(" ", strip=True) if snippet_el else "",
            }
        )
        if len(results) >= max_results:
            break
    return results


def extract_text(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "svg"]):
        tag.decompose()
    text = soup.get_text("\n")
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the web with DuckDuckGo and return a list of result titles, URLs, "
        "and snippets. Follow up with web_fetch to read a specific result."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query."},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 15},
        },
        "required": ["query"],
    }

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        cfg = ctx.config.tools.web
        if not cfg.enabled or not cfg.search_enabled:
            return ToolResult.error("Web search is disabled in this agent's configuration.")

        n = int(args.get("max_results", cfg.max_results))
        try:
            async with httpx.AsyncClient(
                timeout=cfg.timeout,
                headers={"User-Agent": cfg.user_agent},
                follow_redirects=True,
            ) as client:
                resp = await client.post(
                    "https://html.duckduckgo.com/html/", data={"q": args["query"]}
                )
                resp.raise_for_status()
                results = parse_ddg_html(resp.text, n)
        except httpx.HTTPError as exc:
            return ToolResult.error(f"Web search failed: {exc}")

        if not results:
            return ToolResult(content="No results found.")

        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"[{i}] {r['title']}\n{r['url']}\n{r['snippet']}")
        return ToolResult(content="\n\n".join(lines))


class WebFetchTool(Tool):
    name = "web_fetch"
    description = (
        "Fetch a web page by URL and return its main text content. Subject to "
        "safety guardrails: internal/private addresses are blocked and new domains "
        "may require your approval."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The http(s) URL to fetch."},
        },
        "required": ["url"],
    }

    def __init__(self) -> None:
        # Per-session set of domains the user approved via "allow always".
        self._approved: dict[str, set[str]] = {}

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        cfg = ctx.config.tools.web
        if not cfg.enabled:
            return ToolResult.error("The web tool is disabled in this agent's configuration.")

        url = args["url"].strip()
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return ToolResult.error("Only http and https URLs are allowed.")

        domain = (parsed.hostname or "").lower()
        if not domain:
            return ToolResult.error("Could not determine the host from the URL.")

        allowed = await self._domain_allowed(domain, ctx, cfg)
        if not allowed:
            return ToolResult.error(f"Access to '{domain}' was not permitted.")

        try:
            content, final_url = await self._fetch(url, cfg)
        except PermissionError as exc:
            return ToolResult.error(str(exc))
        except httpx.HTTPError as exc:
            return ToolResult.error(f"Failed to fetch the page: {exc}")

        text = extract_text(content)
        if len(text) > cfg.max_content_chars:
            text = text[: cfg.max_content_chars] + "\n[...content truncated]"
        header = f"Fetched: {final_url}\n\n"
        return ToolResult(content=header + (text or "(no readable text content)"))

    async def _fetch(self, url: str, cfg: WebToolConfig) -> tuple[str, str]:
        """Fetch with manual redirect handling so SSRF checks apply per hop."""
        async with httpx.AsyncClient(
            timeout=cfg.timeout,
            headers={"User-Agent": cfg.user_agent},
            follow_redirects=False,
        ) as client:
            current = url
            for _ in range(cfg.max_redirects + 1):
                host = urlparse(current).hostname or ""
                if await _host_blocked(host, cfg):
                    raise PermissionError(
                        f"Refused: '{host}' resolves to a private/internal address (SSRF guard)."
                    )
                resp = await client.get(current)
                if resp.is_redirect and resp.headers.get("location"):
                    current = str(resp.next_request.url) if resp.next_request else resp.headers["location"]
                    continue
                resp.raise_for_status()
                return resp.text, current
            raise httpx.HTTPError("Too many redirects.")

    async def _domain_allowed(self, domain: str, ctx: ToolContext, cfg: WebToolConfig) -> bool:
        policy = cfg.domain_policy
        if policy == "allowlist":
            return _matches(domain, cfg.allowlist)
        if policy == "denylist":
            return not _matches(domain, cfg.denylist)

        # "ask": prompt once per new domain per session.
        if _matches(domain, cfg.denylist):
            return False
        if _matches(domain, cfg.allowlist):
            return True
        approved = self._approved.setdefault(ctx.session_id, set())
        if domain in approved:
            return True
        if ctx.conn is None:
            # Headless / tests: no UI to ask; SSRF guard still applies at fetch time.
            return True
        return await self._request_permission(domain, ctx, approved)

    async def _request_permission(
        self, domain: str, ctx: ToolContext, approved: set[str]
    ) -> bool:
        from acp.schema import AllowedOutcome, PermissionOption, ToolCallUpdate

        options = [
            PermissionOption(option_id="allow_once", name="Allow once", kind="allow_once"),
            PermissionOption(
                option_id="allow_always",
                name=f"Always allow {domain}",
                kind="allow_always",
            ),
            PermissionOption(option_id="reject", name="Reject", kind="reject_once"),
        ]
        tool_call = ToolCallUpdate(
            tool_call_id=f"web-permission-{domain}",
            title=f"Allow web access to {domain}?",
            status="pending",
        )
        try:
            resp = await ctx.conn.request_permission(
                options=options, session_id=ctx.session_id, tool_call=tool_call
            )
        except Exception as exc:  # noqa: BLE001 - if the prompt fails, deny by default
            log.warning("permission request failed for %s: %s", domain, exc)
            return False

        outcome = resp.outcome
        if isinstance(outcome, AllowedOutcome):
            if outcome.option_id == "allow_always":
                approved.add(domain)
            return True
        return False


def web_tools(config: WebToolConfig) -> list[Tool]:
    tools: list[Tool] = [WebFetchTool()]
    if config.search_enabled:
        tools.insert(0, WebSearchTool())
    return tools
