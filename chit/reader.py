"""/read <url> and web search: fetch pages with Apify's RAG Web Browser and summarize them."""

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


SEARCH_PROMPT = """Sum up these web search results for someone reading on a phone in Telegram.
Talk like a friend: short, plain sentences and everyday words.
Start with one or two lines that answer the question.
Then give 3 to 6 short bullets with the facts that matter.
Only use what the results say. If they are thin, say so.
Do not invent links."""


def search_query(text: str) -> str:
    """Strip a leading 'search the web for' / 'look up' style prefix."""
    raw = (text or "").strip()
    raw = re.sub(r"^/search\b\s*", "", raw, flags=re.I)
    raw = re.sub(
        r"^(please\s+)?((search|look)\s+((the|on)\s+)?(web|online)\s+(for\s+)?|"
        r"search\s+for\s+|google\s+|do\s+a\s+web\s+search\s+(for\s+)?|"
        r"look\s+up\s+(on\s+the\s+web\s+|online\s+)?)[:\-]?\s*",
        "", raw, flags=re.I)
    return raw.strip(" ?") or (text or "").strip()


def search_and_summarize(apify, llm, query: str, model: str | None = None) -> str:
    q = search_query(query)
    pages = [p for p in (apify.search(q) or []) if (p.get("markdown") or p.get("url"))]
    if not pages:
        return f"I couldn't find web results for {q!r}."
    sources = []
    chunks = []
    for page in pages[:3]:
        url = page.get("url") or ""
        title = page.get("title") or url or "Result"
        if url:
            sources.append(f"- {title}: {url}")
        chunks.append(f"Title: {title}\nURL: {url}\n{(page.get('markdown') or '')[:4000]}")
    if llm is None:
        return f"Results for {q}:\n" + "\n".join(sources)
    messages = [{"role": "system", "content": SEARCH_PROMPT},
                {"role": "user", "content": f"They asked: {q}\n\n" + "\n\n".join(chunks)}]
    msg = llm.chat(messages, None, max_tokens=500, model=model)
    summary = (msg.get("content") or "").strip() or "Here is what I found."
    return summary + "\n\nSources (fetched with Apify):\n" + "\n".join(sources)
