"""/read <url>: fetch a page with Apify's RAG Web Browser and summarize it."""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://\S+")
MAX_PAGE_CHARS = 12000

SUMMARY_PROMPT = """Summarize this web page for someone reading on a phone in Telegram.
Start with one line saying what the page is. Then 3 to 6 short bullets with the facts \
that matter (numbers, dates, requirements, deadlines). Only use what the page says. \
If the page is empty or blocked, say so."""


def find_url(text: str) -> str:
    m = URL_RE.search(text or "")
    return m.group(0).rstrip(").,>") if m else ""


def read_and_summarize(apify, llm, url: str, model: str | None = None) -> str:
    page = apify.fetch_page(url)
    markdown = (page.get("markdown") or "").strip()
    if not markdown:
        return f"Apify couldn't get any text from {url}."
    title = page.get("title") or url
    if llm is None:
        return f"{title}\n{page.get('url') or url}\n\n{markdown[:1500]}"
    messages = [{"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": f"URL: {page.get('url') or url}\nTitle: {title}\n\n"
                                            f"{markdown[:MAX_PAGE_CHARS]}"}]
    msg = llm.chat(messages, None, max_tokens=500, model=model)
    summary = (msg.get("content") or "").strip() or markdown[:1500]
    return f"{summary}\n\nSource: {page.get('url') or url} (fetched with Apify)"
