#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import asyncio
import json
import os
import re
import sys
import time
import urllib.parse
from html import unescape

import aiohttp
from aiohttp import ClientSession, TCPConnector

BASE_URL = "https://search.ononoki.org/search"

# Conservative headers matching the HAR (minus nav-only bits)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:144.0) Gecko/20100101 Firefox/144.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate, br, zstd",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "same-origin",
    "Sec-Fetch-User": "?1",
}

# -------- HTML extraction helpers (no external parsing libs) --------

# Grab all <article class="result ..."> blocks (non-greedy across newlines)
ARTICLE_RE = re.compile(
    r'<article\s+class="result[^"]*?"[^>]*>(.*?)</article>',
    re.DOTALL | re.IGNORECASE,
)

# Inside an article:
HREF_TITLE_RE = re.compile(
    r'<h3>\s*<a\s+href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>\s*</h3>',
    re.DOTALL | re.IGNORECASE,
)

SNIPPET_RE = re.compile(
    r'<p\s+class="content"\s*>\s*(?P<snippet>.*?)\s*</p>',
    re.DOTALL | re.IGNORECASE,
)

URL_HEADER_RE = re.compile(
    r'<a\s+href="(?P<url>[^"]+)"\s+class="url_header"[^>]*>.*?</a>',
    re.DOTALL | re.IGNORECASE,
)

CACHE_LINK_RE = re.compile(
    r'<a\s+href="(?P<cache>https?://web\.archive\.org/[^"]+)"\s+class="cache_link"[^>]*>cached</a>',
    re.IGNORECASE,
)

ENGINES_RE = re.compile(
    r'<div\s+class="engines">\s*(?P<body>.*?)</div>',
    re.DOTALL | re.IGNORECASE,
)

ENGINES_SPAN_RE = re.compile(
    r"<span>(?P<engine>[^<]+)</span>", re.IGNORECASE
)

# Pagination discovery (# of numbered pages shown)
PAGINATION_PAGEVAL_RE = re.compile(
    r'<form[^>]*class="page_number"[^>]*>.*?name="pageno"\s+value="(?P<num>\d+)"',
    re.DOTALL | re.IGNORECASE,
)

RESULT_COUNT_RE = re.compile(
    r'<p id="result_count"><small>Number of results:\s*(?P<count>[0-9,]+)\s*</small></p>',
    re.IGNORECASE,
)

def strip_tags(html_fragment: str) -> str:
    # Fast tag stripper for small fragments
    text = re.sub(r"<script[^>]*>.*?</script>", "", html_fragment, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return unescape(re.sub(r"\s+", " ", text)).strip()

def parse_articles(html_text: str):
    items = []
    for block in ARTICLE_RE.findall(html_text):
        # link + title
        m = HREF_TITLE_RE.search(block)
        href = unescape(m.group("href")) if m else None
        raw_title = m.group("title") if m else ""
        title = strip_tags(raw_title)

        # url header (the domain link on top)
        m2 = URL_HEADER_RE.search(block)
        url_header = unescape(m2.group("url")) if m2 else None

        # snippet
        m3 = SNIPPET_RE.search(block)
        snippet = strip_tags(m3.group("snippet")) if m3 else ""

        # cache link
        m4 = CACHE_LINK_RE.search(block)
        cache_url = unescape(m4.group("cache")) if m4 else None

        # engines
        engines = []
        m5 = ENGINES_RE.search(block)
        if m5:
            for s in ENGINES_SPAN_RE.findall(m5.group("body")):
                s = strip_tags(s)
                if s:
                    engines.append(s)

        if href or title or snippet:
            items.append(
                {
                    "title": title,
                    "href": href,
                    "display_url": url_header,
                    "snippet": snippet,
                    "engines": engines,
                    "cache": cache_url,
                }
            )
    return items

def parse_result_count(html_text: str):
    m = RESULT_COUNT_RE.search(html_text)
    if not m:
        return None
    try:
        return int(m.group("count").replace(",", ""))
    except Exception:
        return None

def parse_max_page(html_text: str) -> int:
    nums = [int(n) for n in PAGINATION_PAGEVAL_RE.findall(html_text)]
    return max(nums) if nums else 1

# -------- HTTP / crawling --------

async def fetch(session: ClientSession, url: str, params: dict, *, max_retries=3, backoff=0.8) -> str:
    last_err = None
    for attempt in range(max_retries):
        try:
            async with session.get(url, params=params, headers=HEADERS, allow_redirects=True) as resp:
                # Basic handling of soft-blocks or upstream errors
                if resp.status >= 500:
                    raise aiohttp.ClientResponseError(
                        request_info=resp.request_info,
                        history=resp.history,
                        status=resp.status,
                        message=f"Server error {resp.status}",
                        headers=resp.headers,
                    )
                text = await resp.text()
                return text
        except Exception as e:
            last_err = e
            await asyncio.sleep(backoff * (2 ** attempt))
    raise last_err

async def scrape_page(session: ClientSession, query: str, page_no: int) -> dict:
    params = {
        "q": query,
        "category_general": "1",
        "language": "auto",
        "time_range": "",
        "safesearch": "0",
        "theme": "simple",
        "pageno": str(page_no),
    }
    html_text = await fetch(session, BASE_URL, params=params)
    items = parse_articles(html_text)
    return {
        "pageno": page_no,
        "items": items,
        "raw_result_count": parse_result_count(html_text),
    }

async def discover_and_scrape_all(query: str, concurrency: int = 4) -> dict:
    # TCPConnector limits parallelism and keeps DNS reasonably cached
    connector = TCPConnector(limit=concurrency)
    timeout = aiohttp.ClientTimeout(total=60)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # Page 1 first (to discover pagination)
        first = await scrape_page(session, query, 1)
        max_page = 1

        # Try to discover number of pages from HTML of page 1
        # To avoid re-fetching, we parse the HTML again by calling fetch directly once here.
        # (Small extra cost; keeps logic simple & reliable.)
        html_p1 = await fetch(
            session,
            BASE_URL,
            params={
                "q": query,
                "category_general": "1",
                "language": "auto",
                "time_range": "",
                "safesearch": "0",
                "theme": "simple",
                "pageno": "1",
            },
        )
        max_page = parse_max_page(html_p1) or 1

        # Fire off remaining pages
        sem = asyncio.Semaphore(concurrency)

        async def bound(page_no: int):
            async with sem:
                return await scrape_page(session, query, page_no)

        tasks = [asyncio.create_task(bound(p)) for p in range(2, max_page + 1)]
        rest = []
        if tasks:
            rest = await asyncio.gather(*tasks, return_exceptions=False)

    # Merge
    pages = [first] + sorted(rest, key=lambda d: d["pageno"])
    all_items = []
    for p in pages:
        for idx, it in enumerate(p["items"]):
            it["rank_on_page"] = idx + 1
            it["page"] = p["pageno"]
            all_items.append(it)

    # Produce meta
    meta = {
        "instance": BASE_URL,
        "query": query,
        "fetched_at_epoch": int(time.time()),
        "pages_seen": len(pages),
        "max_page_in_ui": max(p["pageno"] for p in pages) if pages else 0,
        "raw_result_count_from_ui": first.get("raw_result_count"),
        "total_items": len(all_items),
        "params": {
            "category_general": 1,
            "language": "auto",
            "time_range": "",
            "safesearch": 0,
            "theme": "simple",
        },
    }

    return {"meta": meta, "items": all_items}

def default_outfile(query: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", query).strip("_")
    if not slug:
        slug = "query"
    ts = time.strftime("%Y%m%d_%H%M%S")
    return f"searx_results_{slug}_{ts}.json"

async def main():
    if len(sys.argv) != 2:
        print("Usage: python searx.py \"your search query\"")
        sys.exit(1)

    query = sys.argv[1].strip()
    if not query:
        print("Error: empty query.")
        sys.exit(1)

    data = await discover_and_scrape_all(query)
    outfile = default_outfile(query)
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Wrote {data['meta']['total_items']} results from {data['meta']['pages_seen']} page(s) to {outfile}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
