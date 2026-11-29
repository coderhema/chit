"""Auto-memory: notice facts worth keeping in normal chat and save them per chat.

Runs after the reply, in a background thread, so it never slows the answer.
Steps: a cheap regex gate, then Jev (if connected) asks "is there a durable
personal fact here?", then the fast chat model writes one clean note with any
relative date turned into an absolute one. Near-duplicates are skipped."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from datetime import timezone

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore

log = logging.getLogger(__name__)

DEFAULT_TZ = "Africa/Lagos"

_DAYS = r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu|thurs|fri|sat|sun"
_MONTHS = (r"january|february|march|april|may|june|july|august|september|october|november|"
           r"december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
_FACTY = re.compile(
    r"\b(my|i'm|i am|i have|i've got|i got|i will|i'll|i need to|i must|i plan|i'm going|"
    r"i prefer|i like|i love|i hate|i don't like|i usually|i always|i never|i live|i work|"
    r"i study|we have|we're|our|remind me|don't forget|remember that|note that|"
    r"deadline|due|exam|test on|meeting|interview|appointment|birthday|anniversary|flight|"
    r"trip|class|lecture|submission|launch|demo day|favou?rite|allergic)\b", re.I)
_WHEN = re.compile(
    rf"\b({_DAYS}|{_MONTHS}|today|tonight|tomorrow|next week|next month|this weekend|"
    rf"weekend|morning|evening|noon|midnight|\d{{1,2}}(:\d{{2}})?\s?(am|pm)|\d{{1,2}}:\d{{2}}|"
    rf"\d{{1,2}}(st|nd|rd|th)|\d{{4}}-\d{{2}}-\d{{2}})\b", re.I)
_QUESTION = re.compile(r"^\s*(when|what|where|who|which|how|did|do|does|is|are|can|could|"
                       r"should|will|would)\b.*\?\s*$", re.I | re.S)


def worth_checking(text: str) -> bool:
    """Cheap gate: a statement that mentions the person and a fact or a time."""
    raw = (text or "").strip()
    if len(raw) < 8 or raw.startswith("/") or len(raw) > 600:
        return False
    if _QUESTION.match(raw):
        return False
    return bool(_FACTY.search(raw)) or (bool(_WHEN.search(raw)) and
                                        bool(re.search(r"\b(i|my|we|our|me)\b", raw, re.I)))


def _zone(tz: str):
    try:
        return ZoneInfo(tz)
    except Exception:  # no tzdata on the box: Lagos is UTC+1 all year
        return timezone(timedelta(hours=1), "WAT")


def now_line(tz: str = DEFAULT_TZ, now: datetime | None = None) -> str:
    zone = _zone(tz)
    now = (now or datetime.now(zone)).astimezone(zone)
    abbr = now.strftime("%Z") or tz
    return now.strftime(f"%A %d %B %Y, %H:%M {abbr}") + f" ({tz})"


def calendar_hint(tz: str = DEFAULT_TZ, now: datetime | None = None) -> str:
    """The next 8 days with weekday names, so the model can resolve 'Friday'."""
    zone = _zone(tz)
    now = (now or datetime.now(zone)).astimezone(zone)
    days = [(now + timedelta(days=i)) for i in range(8)]
    return ", ".join(d.strftime("%a %d %b %Y") for d in days)


EXTRACT_PROMPT = """You keep a short memory for one person who chats with you.
Decide if their message has a fact worth keeping for later: a plan, date, time, \
deadline, event, preference, or a stable detail about them. Small talk, opinions \
about the chat, and questions are not facts.

Now: {now}
Next days: {days}

If there is a fact, write ONE short note as a plain fact, with no "I", "you" or "they" \
at the start. Example: "Exam on Friday 4 December 2026 at 09:00 WAT." or \
"Prefers tea over coffee." Turn relative times into absolute ones: "Friday at 9" \
becomes "Friday 4 December 2026 at 09:00 WAT". Keep names and places as written.
Reply with JSON only: {{"save": true, "note": "..."}} or {{"save": false}}"""

JEV_QUESTION = {
    "durable_fact": {
        "type": "noul",
        "instructions": ("Does this chat message share a durable personal fact worth "
                         "remembering later, such as a plan, date, deadline, event, "
                         "preference or stable detail about the sender?"),
    }
}


def _parse(content: str) -> dict:
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def _norm(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


class AutoMemory:
    def __init__(self, llm, jev=None, model: str | None = None, tz: str = DEFAULT_TZ,
                 jev_threshold: float = 0.5, dup_score: float = 0.95):
        self.llm = llm
        self.jev = jev
        self.model = model
        self.tz = tz
        self.jev_threshold = jev_threshold
        self.dup_score = dup_score

    def jev_says_fact(self, text: str) -> bool | None:
        if self.jev is None:
            return None
        try:
            ans = self.jev.ask(text, JEV_QUESTION).get("durable_fact") or {}
            p = float(ans.get("noul"))
        except Exception as exc:
            log.warning("jev fact gate failed: %s", exc)
            return None
        log.info("automem jev durable_fact=%.2f", p)
        return p >= self.jev_threshold

    def extract(self, text: str, now: datetime | None = None) -> str:
        prompt = EXTRACT_PROMPT.format(now=now_line(self.tz, now), days=calendar_hint(self.tz, now))
        msg = self.llm.chat([{"role": "system", "content": prompt},
                             {"role": "user", "content": text}],
                            None, max_tokens=160, model=self.model)
        data = _parse(msg.get("content") or "")
        note = (data.get("note") or "").strip() if data.get("save") else ""
        return note[:300]

    def is_duplicate(self, memory, project: str, note: str) -> bool:
        scored = getattr(memory, "recall_scored", None)
        try:
            if callable(scored):
                for text, score in scored(project, note, 3):
                    if score >= self.dup_score or _norm(text) == _norm(note):
                        return True
                return False
            for text in memory.recall(project, note, 3):
                a, b = _norm(text), _norm(note)
                if a and b and len(a & b) / len(a | b) >= 0.8:
                    return True
        except Exception as exc:
            log.warning("duplicate check failed: %s", exc)
        return False

    def process(self, memory, project: str, text: str, now: datetime | None = None) -> str:
        """The saved note, or "" if nothing was saved."""
        if not worth_checking(text):
            return ""
        if self.jev_says_fact(text) is False:
            return ""
        try:
            note = self.extract(text, now)
        except Exception as exc:
            log.warning("automem extract failed: %s", exc)
            return ""
        if not note or self.is_duplicate(memory, project, note):
            return ""
        memory.remember(project, note)
        log.info("automem saved a note for %s", project)
        return note
