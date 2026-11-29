"""Co-author credit on commits and pull requests Chit opens."""

from __future__ import annotations

DEFAULT_NAME = "Chit"
DEFAULT_EMAIL = "chit@users.noreply.github.com"
PR_FOOTER = "Co-authored with Chit 🐥"


def trailer(name: str = DEFAULT_NAME, email: str = DEFAULT_EMAIL) -> str:
    name = (name or DEFAULT_NAME).strip() or DEFAULT_NAME
    email = (email or DEFAULT_EMAIL).strip() or DEFAULT_EMAIL
    return f"Co-authored-by: {name} <{email}>"


def commit_message(message: str, name: str = DEFAULT_NAME, email: str = DEFAULT_EMAIL) -> str:
    """Append a Co-authored-by trailer (blank line before it, per git convention)."""
    line = trailer(name, email)
    text = (message or "").rstrip()
    if not text:
        return line + "\n"
    if line in text.splitlines():
        return text + "\n"
    return text + "\n\n" + line + "\n"


def pr_body(body: str) -> str:
    """Append the PR footer if it is not already present."""
    text = (body or "").rstrip()
    if PR_FOOTER in text:
        return text + "\n"
    if not text:
        return PR_FOOTER + "\n"
    return text + "\n\n" + PR_FOOTER + "\n"
