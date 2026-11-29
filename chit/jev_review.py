"""A calibrated second opinion on every diff card, from TypeSafe AI's Jev.

Jev answers typed questions with probabilities instead of prose, so the card can
show "risk: low (confidence 0.91)" rather than a model's guess in words. The
check is best-effort: if the connector is missing or slow, the card goes out
without it."""

from __future__ import annotations

import logging
from typing import Protocol

log = logging.getLogger(__name__)

MAX_DIFF_CHARS = 24000  # stays well inside Jev's 32k per-question context

RISK_LEVELS = ["low", "medium", "high"]

QUESTIONS: dict[str, dict] = {
    "risk": {
        "type": "score",
        "instructions": "How risky is it to merge this code change?",
        "criteria": [
            "Low: tests, docs, or a small contained fix",
            "Medium: changes behavior in a few places",
            "High: broad, security-sensitive, destructive, or touches config, CI or deploys",
        ],
    },
    "matches_request": {
        "type": "noul",
        "instructions": "Does the diff do what the title and description say, and nothing unrelated?",
    },
    "has_tests": {
        "type": "noul",
        "instructions": "Does the diff add or update tests that cover the change?",
    },
    "leaks_secret": {
        "type": "noul",
        "instructions": "Does the diff add or expose a credential, token, password or private key?",
    },
}


class Asker(Protocol):
    def ask(self, state, questions: dict[str, dict]) -> dict[str, dict]: ...


def _pct(answer: dict | None) -> str:
    if not answer or answer.get("noul") is None:
        return "?"
    return f"{round(float(answer['noul']) * 100)}%"


def risk_label(score: float) -> str:
    idx = min(len(RISK_LEVELS) - 1, max(0, round(score)))
    return RISK_LEVELS[idx]


def format_review(answers: dict[str, dict]) -> str:
    risk = answers.get("risk") or {}
    lines = ["Jev check (TypeSafe AI)"]
    if risk.get("score") is not None:
        score = float(risk["score"])
        conf = risk.get("confidence")
        conf_txt = f", confidence {float(conf):.2f}" if conf is not None else ""
        lines.append(f"- Risk: {risk_label(score)} ({score:.2f} of 2{conf_txt})")
    lines.append(f"- Matches the request: {_pct(answers.get('matches_request'))}")
    lines.append(f"- Adds or updates tests: {_pct(answers.get('has_tests'))}")
    leak = answers.get("leaks_secret") or {}
    lines.append(f"- Exposes a secret: {_pct(leak)}")
    warn = (risk.get("score") is not None and risk_label(float(risk["score"])) == "high") or \
        float(leak.get("noul") or 0) >= 0.5
    if warn:
        lines.append("Look closely before you approve.")
    return "\n".join(lines)


def review_diff(jev: Asker | None, title: str, body: str, stat: str, diff: str) -> str:
    """Formatted Jev review for a proposal, or "" when Jev is off or fails."""
    if jev is None:
        return ""
    state = {"title": title, "description": body, "diffstat": stat,
             "diff": (diff or "")[:MAX_DIFF_CHARS]}
    try:
        answers = jev.ask(state, QUESTIONS)
    except Exception as exc:  # never block the diff card on the review
        log.warning("jev review failed: %s", exc)
        return ""
    if not answers:
        return ""
    return format_review(answers)
