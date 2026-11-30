"""Parse tool calls written into model text (GLM-style XML and similar).

Some models put calls in `content` as markup instead of the structured
`tool_calls` field. We turn those into the same shape the agent loop already
runs, and we strip the markup so it is never sent to Telegram.
"""

from __future__ import annotations

import json
import re
import uuid

TOOL_BLOCK = re.compile(r"<tool_calls?\b[^>]*>(.*?)</tool_calls?>", re.I | re.S)
UNCLOSED = re.compile(r"<tool_calls?\b[^>]*>.*\Z", re.I | re.S)
ARG_KV = re.compile(
    r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>",
    re.I | re.S)
PARAM = re.compile(r"<parameter\s+name=\"([^\"]+)\"[^>]*>\s*(.*?)\s*</parameter>",
                   re.I | re.S)
INVOKE = re.compile(r"<invoke\s+name=\"([^\"]+)\"[^>]*>(.*?)</invoke>", re.I | re.S)
NAME_ATTR = re.compile(r"<tool_calls?\b[^>]*\bname=\"([^\"]+)\"", re.I)

NAME_ALIASES = {
    "list_directory": "list_files",
    "list_dir": "list_files",
    "listdir": "list_files",
    "ls": "run_command",
    "shell": "run_command",
    "bash": "run_command",
    "sh": "run_command",
    "terminal": "run_command",
    "run_shell": "run_command",
    "execute": "run_command",
    "exec": "run_command",
    "read": "read_file",
    "cat": "read_file",
    "get_file": "read_file",
    "search": "search_code",
    "grep": "search_code",
    "write": "write_file",
    "edit_file": "write_file",
    "str_replace": "write_file",
}

ARG_ALIASES = {
    "cmd": "command",
    "dir": "path",
    "directory": "path",
    "filepath": "path",
    "file_path": "path",
    "file": "path",
    "regex": "pattern",
    "target": "path",
}

_NEEDS_REPO = {"list_files", "read_file", "search_code", "write_file",
               "run_command", "show_diff", "propose_changes"}


def strip_tool_markup(text: str) -> str:
    """Remove tool-call markup and return leftover plain sentences."""
    raw = text or ""
    clean = TOOL_BLOCK.sub(" ", raw)
    clean = INVOKE.sub(" ", clean)
    clean = UNCLOSED.sub(" ", clean)
    clean = re.sub(r"</?tool_calls?\b[^>]*>", " ", clean, flags=re.I)
    clean = re.sub(r"</?arg_(?:key|value)>", " ", clean, flags=re.I)
    clean = re.sub(r"[ \t]+", " ", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    return clean.strip()


def _as_call(name: str, args: dict) -> dict:
    return {
        "id": f"text_{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
        "_from_text": True,
    }


def _parse_json_body(inner: str) -> list[dict]:
    body = inner.strip()
    if not body:
        return []
    if body.startswith("```"):
        body = re.sub(r"^```(?:json)?\s*", "", body)
        body = re.sub(r"\s*```$", "", body)
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return []
    items = data if isinstance(data, list) else [data]
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("tool") or item.get("function") or ""
        if isinstance(name, dict):
            name = name.get("name") or ""
            args = item.get("function", {}).get("arguments") or item.get("arguments") or {}
        else:
            args = item.get("arguments") or item.get("args") or item.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"input": args}
        if name:
            out.append(_as_call(str(name).strip(), args if isinstance(args, dict) else {}))
    return out


def _parse_xml_body(inner: str, raw_tag: str = "") -> list[dict]:
    stripped = inner.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        parsed = _parse_json_body(stripped)
        if parsed:
            return parsed
    args = {k.strip(): v for k, v in ARG_KV.findall(inner)}
    if not args:
        args = {k.strip(): v for k, v in PARAM.findall(inner)}
    name = ""
    attr = NAME_ATTR.search(raw_tag or "")
    if attr:
        name = attr.group(1).strip()
    if not name:
        head = re.split(r"<arg_key|<parameter\b", inner, maxsplit=1, flags=re.I)[0]
        head = re.sub(r"<[^>]+>", " ", head)
        name = " ".join(head.split()).strip()
    if not name:
        return _parse_json_body(inner)
    if args:
        return [_as_call(name, args)]
    # Name plus leftover JSON, e.g. list_files\n{"repo": "chit"}
    rest = inner[len(inner.split("<")[0]):].strip() if "<" in inner else ""
    json_part = inner[len(name):].strip() if inner.strip().startswith(name) else rest
    parsed = _parse_json_body(json_part) if json_part else []
    if parsed:
        # The JSON may already include the name; if it was only args, attach them
        return parsed
    return [_as_call(name, {})]


def extract_tool_calls(content: str) -> tuple[str, list[dict]]:
    """Return (plain text, structured tool_calls) from a model content string."""
    raw = content or ""
    calls: list[dict] = []

    def take_block(match: re.Match) -> str:
        parsed = _parse_xml_body(match.group(1), match.group(0))
        if not parsed:
            parsed = _parse_json_body(match.group(1))
        calls.extend(parsed)
        return " "

    text = TOOL_BLOCK.sub(take_block, raw)
    for match in INVOKE.finditer(text):
        calls.extend([_as_call(match.group(1).strip(),
                               {k.strip(): v for k, v in PARAM.findall(match.group(2))})])
    text = INVOKE.sub(" ", text)
    # A trailing unclosed <tool_call>...
    leftover = UNCLOSED.search(text)
    if leftover and not calls:
        calls.extend(_parse_xml_body(re.sub(r"^<tool_calls?\b[^>]*>", "", leftover.group(0),
                                            flags=re.I), leftover.group(0)))
    text = UNCLOSED.sub(" ", text)
    return strip_tool_markup(text), calls


def normalize_call(name: str, args: dict, default_repo: str = "") -> tuple[str, dict]:
    """Map common generic tool names/args onto Chit's toolbox."""
    raw_name = (name or "").strip()
    mapped = NAME_ALIASES.get(raw_name.lower().replace(" ", "_"), raw_name)
    out: dict = {}
    for key, value in (args or {}).items():
        dest = ARG_ALIASES.get(key.lower(), key)
        if mapped == "recall" and key.lower() == "query":
            dest = "query"
        out[dest] = value
    if mapped == "run_command" and "command" not in out:
        path = out.get("path") or "."
        out["command"] = f"ls -la {path}"
    if mapped in _NEEDS_REPO and not out.get("repo"):
        if default_repo:
            out["repo"] = default_repo
        elif mapped == "list_files" and out.get("path", ".") in {".", "", "/"}:
            mapped, out = "list_repos", {}
    return mapped, out
