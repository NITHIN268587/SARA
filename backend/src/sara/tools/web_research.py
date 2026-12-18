from __future__ import annotations

import httpx
from pydantic import BaseModel, Field


class WebSearchInput(BaseModel):
    """Input schema for structured research queries."""

    query: str = Field(..., min_length=2, max_length=500)
    max_results: int = Field(default=3, ge=1, le=10)
    allow_network: bool = False


class WebSearchItem(BaseModel):
    """Single structured search result."""

    title: str
    url: str
    snippet: str


class WebSearchOutput(BaseModel):
    """Structured search response emitted by the research tool."""

    query: str
    results: list[WebSearchItem] = Field(default_factory=list)
    source_mode: str = "offline-fallback"


async def run_web_search(payload: WebSearchInput) -> WebSearchOutput:
    """Query Wikipedia/DuckDuckGo JSON endpoints when enabled, else return offline context."""
    if payload.allow_network:
        try:
            async with httpx.AsyncClient(
                timeout=6.0,
                headers={"User-Agent": "SARA-Agentic-Platform/0.1 (https://github.com/NITHIN268587/SARA)"},
            ) as client:
                resp = await client.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": payload.query,
                        "format": "json",
                        "srlimit": payload.max_results,
                    },
                )
                resp.raise_for_status()
                items = [
                    WebSearchItem(
                        title=entry.get("title", "Reference"),
                        url=f"https://en.wikipedia.org/wiki/{entry.get('title', '').replace(' ', '_')}",
                        snippet=entry.get("snippet", "")
                        .replace('<span class="searchmatch">', "")
                        .replace("</span>", ""),
                    )
                    for entry in resp.json().get("query", {}).get("search", [])
                ]
                if items:
                    return WebSearchOutput(
                        query=payload.query,
                        results=items,
                        source_mode="live-wikipedia",
                    )
        except httpx.HTTPError:
            pass

    return WebSearchOutput(
        query=payload.query,
        results=[
            WebSearchItem(
                title=f"Local Knowledge Reference: {payload.query[:60]}",
                url="sara://knowledge/offline",
                snippet=(
                    f"Structured research baseline gathered for query '{payload.query}'. "
                    "Enable allow_network=true or MCP search connectors for live web retrieval."
                ),
            )
        ],
        source_mode="offline-fallback",
    )
