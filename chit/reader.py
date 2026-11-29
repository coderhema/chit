"""/read <url>: fetch a page with Apify's RAG Web Browser and summarize it."""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://\S+")
MAX_PAGE_CHARS = 12000

SUMMARY_PROMPT = """Sum up this web page for someone reading on a phone in Telegram.
Talk like a friend: short, plain sentences and everyday words.
Start with one line that says what the page is. Then give 3 to 6 short bullets with the \
facts that matter (numbers, dates, requirements, deadlines).
If the person asked something about the page, answer that first, in one or two lines.
Only use what the page says. If the page is empty or blocked, say so."""


def find_url(text: str) -> str:
    m = URL_RE.search(text or "")
    return m.group(0).rstrip(").,>") if m else ""


def read_and_summarize(apify, llm, url: str, model: str | None = None,
                       question: str = "") -> str:
    page = apify.fetch_page(url)
    markdown = (page.get("markdown") or "").strip()
    if not markdown:
        return f"Apify couldn't get any text from {url}."
    title = page.get("title") or url
    if llm is None:
        return f"{title}\n{page.get('url') or url}\n\n{markdown[:1500]}"
    messages = [{"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": f"URL: {page.get('url') or url}\nTitle: {title}\n"
                                            + (f"They asked: {question}\n" if question else "")
                                            + f"\n{markdown[:MAX_PAGE_CHARS]}"}]
    msg = llm.chat(messages, None, max_tokens=500, model=model)
    summary = (msg.get("content") or "").strip() or markdown[:1500]
    return f"{summary}\n\nSource: {page.get('url') or url} (fetched with Apify)"
