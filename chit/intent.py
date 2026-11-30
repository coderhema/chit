"""Intent routing: pick the right action from a normal message, so nobody needs
slash commands (they still work as shortcuts).

Clear cases are decided by cheap patterns. When a message has a weak cue but
the patterns can't decide, Jev (TypeSafe AI) answers one `choice` question with
a calibrated confidence. Everything else is plain chat, which still looks up
the person's notes before it answers."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from .reader import find_url
from .stickers import is_plain_chat

log = logging.getLogger(__name__)

REMEMBER, RECALL, READ_URL, SEARCH_WEB, CODE, STATUS, REPOS, DIFF, CHAT = (
    "remember", "recall", "read_url", "search_web", "code", "status", "repos", "diff", "chat")


@dataclass
class Intent:
    action: str
    arg: str = ""
    source: str = "rule"  # rule | jev | default
    confidence: float = 1.0


_REMEMBER = re.compile(
    r"^\s*(please\s+)?(remember|note|don'?t forget|do not forget|keep in mind|save|"
    r"make a note|take note|jot down)\b(\s+(that|this|:))?\s*[:,-]?\s*(?P<rest>.+)$", re.I | re.S)
_RECALL = re.compile(
    r"\b(what do you (remember|know) about me|what have i told you|what did i (tell|say)|"
    r"(show|list|read)( me)? my notes|what('?s| is) in my notes|my notes|"
    r"what do you remember|do you remember( anything)?$)", re.I)
_STATUS = re.compile(
    r"\b(are you (up|online|alive|awake|working|there)|(your|bot|chit'?s?) status|"
    r"what model are you|which model|what('?s| is) connected|which connectors|"
    r"how are you set ?up|are the connectors)\b", re.I)
_REPOS = re.compile(r"\b(what|which|list|show)( me)?( the)? repos\b|\brepos (do you have|on disk)\b",
                    re.I)
_DIFF = re.compile(
    r"\b(show|open|see|view)( me)?( the| my)?( latest| last)? (diff|changes|proposal)\b"
    r"|\bwhat changes (did you make|have you made|you made)\b",
    re.I)
_SEARCH = re.compile(
    r"^\s*(please\s+)?("
    r"search the web(\s+for)?|search online(\s+for)?|google|"
    r"do a web search(\s+for)?|search (the web|online)|"
    r"look up( on the web| online)?"
    r")\s*[:\-]?\s*(?P<q>.+)$",
    re.I)
_GITHUB_REPO = re.compile(r"https?://(www\.)?github\.com/[\w.-]+/[\w.-]+", re.I)
_CODE_VERBS = re.compile(r"\b(clone|fix|run|test|tests|refactor|patch|open a pr|pr|commit|"
                         r"implement|debug|build)\b", re.I)
# Questions that ask for an explanation, not for work on a repo.
_EXPLAIN_Q = re.compile(r"^\s*(can you |could you |please )?(explain|what is|what are|what's|"
                        r"why (do|does|is|are)|how (do|does|can|should|would) (i|you|we|it|one)|"
                        r"tell me (how|what|why)|teach me|walk me through|difference between)\b",
                        re.I)
_ACT_ON_REPO = re.compile(r"(\b[\w/-]+\.(py|js|ts|go|rs|java|rb|md|json|yml|yaml|toml)\b|"
                          r"\b(this|my|the|that) (repo|repository|project|codebase)\b|"
                          r"\bdemo/|\bin (the )?demo\b)", re.I)
# "is there a demo folder?", "check the demo directory", "list the files"
_DEMO_WORK = re.compile(
    r"\b((the )?demo (folder|directory|tests?|app|repo)|demo/|"
    r"in (the )?demo\b|is there a demo|"
    r"(list|show|check|look at|open|browse)( me)?( the)? "
    r"(demo|files|directory|folder|workspace))\b",
    re.I)
# Weak cues: worth one Jev question when no rule fired.
_CUES = re.compile(r"\b(remember|forget|note|notes|told you|link|page|article|status|"
                   r"connected|repo|diff|changes|saved|remind)\b", re.I)

JEV_OPTIONS = {
    REMEMBER: "The person asks to save or remember a fact for later",
    RECALL: "The person asks what was saved or told before",
    READ_URL: "The person wants a web page read or summarized",
    CODE: "A coding task on a repository: read, change, test or fix code",
    STATUS: "The person asks about the bot's own status, model or connectors",
    CHAT: "Normal conversation or a question to answer directly",
}


def route(text: str, jev=None, threshold: float = 0.6) -> Intent:
    raw = (text or "").strip()
    if not raw:
        return Intent(CHAT, source="default")
    url = find_url(raw)
    if url:
        if _GITHUB_REPO.search(url) or _CODE_VERBS.search(raw.replace(url, "")):
            return Intent(CODE, url)
        return Intent(READ_URL, url)
    m = _REMEMBER.match(raw)
    if m and not raw.rstrip().endswith("?"):
        return Intent(REMEMBER, m.group("rest").strip())
    if _RECALL.search(raw):
        return Intent(RECALL, raw)
    m = _SEARCH.match(raw)
    if m and not _ACT_ON_REPO.search(raw) and not _DEMO_WORK.search(raw):
        return Intent(SEARCH_WEB, (m.group("q") or "").strip())
    if _STATUS.search(raw):
        return Intent(STATUS)
    if _REPOS.search(raw):
        return Intent(REPOS)
    if _DIFF.search(raw):
        return Intent(DIFF)
    if _DEMO_WORK.search(raw):
        return Intent(CODE, raw)
    if not is_plain_chat(raw):
        if _EXPLAIN_Q.search(raw) and not _ACT_ON_REPO.search(raw):
            return Intent(CHAT, raw)  # answer it; no tools needed
        return Intent(CODE, raw)
    if jev is not None and _CUES.search(raw):
        try:
            ans = jev.ask(raw, {"action": {
                "type": "choice",
                "instructions": "What does this Telegram message to a coding assistant ask for?",
                "criteria": JEV_OPTIONS}}).get("action") or {}
            choice, conf = ans.get("choice"), float(ans.get("confidence") or 0)
            log.info("intent jev choice=%s confidence=%.2f", choice, conf)
            if choice in JEV_OPTIONS and conf >= threshold:
                arg = raw if choice != REMEMBER else raw
                return Intent(choice, arg, "jev", conf)
        except Exception as exc:
            log.warning("jev intent failed: %s", exc)
    return Intent(CHAT, source="default")
