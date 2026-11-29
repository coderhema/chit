"""Co-author credit on commits and pull requests Chit opens."""

from __future__ import annotations

DEFAULT_NAME = "Chit"
# Not linked to any GitHub account. (The old default, chit@users.noreply.github.com,
# is the legacy noreply address of a real 2008 GitHub user named "chit", so GitHub
# would have credited a stranger.) Legacy username@ noreply addresses only exist for
# accounts made before July 2017, so nobody can claim this one later.
DEFAULT_EMAIL = "chit-your-bot@users.noreply.github.com"
PR_FOOTER = "Co-authored with Chit 🐥"


def noreply_email(user_id: int, login: str) -> str:
    """GitHub's noreply address for an account: ID+login@users.noreply.github.com.
    Works for users and for GitHub App bots (login like 'my-app[bot]')."""
    return f"{int(user_id)}+{login}@users.noreply.github.com"


def resolve_github_coauthor(gh, login: str) -> tuple[str, str]:
    """(name, email) for a GitHub login, so the co-author shows with its avatar."""
    user = gh.request("GET", f"users/{login.strip().lstrip('@')}")
    return (user.get("name") or user["login"]), noreply_email(user["id"], user["login"])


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
