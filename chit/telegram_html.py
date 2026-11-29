"""Convert LLM markdown into Telegram HTML (parse_mode=HTML)."""

from __future__ import annotations

import html as html_lib
import re

TELEGRAM_LIMIT = 4096

_FENCE = re.compile(r"^```([\w+-]*)[ \t]*$")
_HR = re.compile(r"^(?:\s*[-*_]){3,}\s*$")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_QUOTE = re.compile(r"^>\s?(.*)$")
_UL = re.compile(r"^(\s*)([-*+])\s+(.*)$")
_OL = re.compile(r"^(\s*)(\d+)\.\s+(.*)$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_LANG = re.compile(r"[^a-zA-Z0-9+-]+")

# Emphasis, after HTML-escaping so '<' in the source cannot introduce tags.
_BOLD_ITALIC = re.compile(r"\*\*\*(.+?)\*\*\*")
_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_STRIKE = re.compile(r"~~(.+?)~~")
_ITALIC_STAR = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_ITALIC_UND = re.compile(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)")
_CODE = re.compile(r"`([^`]+)`")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


def escape(text: str) -> str:
    """Escape &, < and > for Telegram HTML text nodes."""
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def escape_attr(text: str) -> str:
    return escape(text).replace('"', "&quot;")


def to_html(markdown: str) -> str:
    """Turn markdown into Telegram-safe HTML. Empty input stays empty."""
    if not markdown:
        return ""
    text = markdown.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        fence = _FENCE.match(line.strip())
        if fence:
            lang = fence.group(1)
            body, i = _collect_fence(lines, i + 1)
            out.append(_render_fence(lang, body))
            continue
        if _is_table_start(lines, i):
            block, i = _collect_table(lines, i)
            out.append(_render_table(block))
            continue
        if _HR.match(line) and not _HEADING.match(line):
            i += 1
            continue
        heading = _HEADING.match(line)
        if heading:
            if out and out[-1] != "":
                out.append("")
            out.append(f"<b>{_inline(heading.group(2))}</b>")
            i += 1
            continue
        if _QUOTE.match(line):
            quoted, i = _collect_quote(lines, i)
            inner = "\n".join(_inline(q) for q in quoted)
            out.append(f"<blockquote>{inner}</blockquote>")
            continue
        ul = _UL.match(line)
        if ul:
            out.append(_render_bullet(ul.group(1), ul.group(3)))
            i += 1
            continue
        ol = _OL.match(line)
        if ol:
            indent = " " * _indent_level(ol.group(1)) * 2
            out.append(f"{indent}{ol.group(2)}. {_inline(ol.group(3))}")
            i += 1
            continue
        if line.strip() == "":
            if not out or out[-1] != "":
                out.append("")
            i += 1
            continue
        out.append(_inline(line))
        i += 1
    # Trim a single trailing blank line; keep internal spacing.
    while out and out[-1] == "":
        out.pop()
    while out and out[0] == "":
        out.pop(0)
    return "\n".join(out)


def strip_markdown(markdown: str) -> str:
    """Readable plain text: markdown syntax removed, entities unescaped."""
    rendered = to_html(markdown or "")
    # Keep pre line breaks; drop tags.
    plain = re.sub(r"<[^>]+>", "", rendered)
    return html_lib.unescape(plain)


def chunk_html(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Split HTML at `limit` without breaking tags; reopen <pre>/<code> (and others)."""
    if not text:
        return [""]
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    pos = 0
    carried: list[tuple[str, str]] = []
    n = len(text)
    while pos < n:
        prefix = _open_tags(carried)
        last_nl = last_sp = last_any = None  # (cut, stack)
        stack = list(carried)
        state = "text"
        tag_start = pos
        i = pos
        while i <= n:
            if state == "text" and i > pos:
                if _fits(prefix, text[pos:i], stack, limit):
                    last_any = (i, list(stack))
                    if text[i - 1] == "\n":
                        last_nl = last_any
                    elif text[i - 1].isspace():
                        last_sp = last_any
                elif last_any is not None and len(prefix) + (i - pos) >= limit:
                    break
            if i == n:
                break
            ch = text[i]
            if state == "text":
                if ch == "<":
                    state = "tag"
                    tag_start = i
                elif ch == "&":
                    state = "entity"
                i += 1
            elif state == "tag":
                if ch == ">":
                    state = "text"
                    stack = _apply_tag(stack, text, tag_start, i + 1)
                i += 1
            else:  # entity
                if ch == ";":
                    state = "text"
                    i += 1
                elif ch.isalnum() or ch == "#":
                    i += 1
                else:
                    state = "text"
                    # don't consume; this char is text
        if i >= n and _fits(prefix, text[pos:n], stack, limit):
            cut, cut_stack = n, stack
        else:
            picked = last_nl or last_sp or last_any
            if picked is None:
                cut, cut_stack = _forced_cut(text, pos, prefix, carried, limit)
            else:
                cut, cut_stack = picked
        body = text[pos:cut]
        if cut < n:
            body = body.rstrip("\n")
        chunk = prefix + body + _close_tags(cut_stack)
        if not chunk:
            cut = min(n, pos + 1)
            cut_stack = _stack_at(text, pos, cut, carried)
            chunk = prefix + text[pos:cut] + _close_tags(cut_stack)
        chunks.append(chunk)
        pos = cut
        if pos < n and text[pos] == "\n":
            pos += 1
        carried = cut_stack
    return chunks or [""]




def _fits(prefix: str, body: str, stack: list[tuple[str, str]], limit: int) -> bool:
    return len(prefix) + len(body) + len(_close_tags(stack)) <= limit


def _open_tags(stack: list[tuple[str, str]]) -> str:
    return "".join(open_tag for _name, open_tag in stack)


def _close_tags(stack: list[tuple[str, str]]) -> str:
    return "".join(f"</{name}>" for name, _open in reversed(stack))


def _apply_tag(stack: list[tuple[str, str]], text: str, start: int, end: int) -> list[tuple[str, str]]:
    raw = text[start:end]
    if raw.startswith("</"):
        name = re.match(r"</([a-zA-Z0-9-]+)", raw)
        if name:
            tag = name.group(1).lower()
            for j in range(len(stack) - 1, -1, -1):
                if stack[j][0] == tag:
                    return stack[:j]
        return stack
    if raw.startswith("<!") or raw.endswith("/>"):
        return stack
    name = re.match(r"<([a-zA-Z0-9-]+)", raw)
    if not name:
        return stack
    return stack + [(name.group(1).lower(), raw)]


def _stack_at(text: str, start: int, end: int, init: list[tuple[str, str]]) -> list[tuple[str, str]]:
    stack = list(init)
    i = start
    state = "text"
    tag_start = start
    while i < end:
        ch = text[i]
        if state == "tag":
            if ch == ">":
                state = "text"
                stack = _apply_tag(stack, text, tag_start, i + 1)
            i += 1
            continue
        if state == "entity":
            if ch == ";" or not (ch.isalnum() or ch in "#"):
                state = "text"
                if ch != ";":
                    continue
            i += 1
            continue
        if ch == "<":
            state = "tag"
            tag_start = i
        elif ch == "&":
            state = "entity"
        i += 1
    return stack


def _forced_cut(text: str, start: int, prefix: str, init: list[tuple[str, str]],
                limit: int) -> tuple[int, list[tuple[str, str]]]:
    stack = list(init)
    last = start
    last_stack = list(init)
    state = "text"
    i = start
    tag_start = start
    while i < len(text):
        ch = text[i]
        if state == "text":
            if ch == "<":
                if _fits(prefix, text[start:i], stack, limit):
                    last, last_stack = i, list(stack)
                state = "tag"
                tag_start = i
            elif ch == "&":
                if _fits(prefix, text[start:i], stack, limit):
                    last, last_stack = i, list(stack)
                state = "entity"
            else:
                if _fits(prefix, text[start:i + 1], stack, limit):
                    last, last_stack = i + 1, list(stack)
                elif _fits(prefix, text[start:i], stack, limit):
                    last, last_stack = i, list(stack)
                    break
                else:
                    break
            i += 1
            continue
        if state == "tag":
            if ch == ">":
                state = "text"
                stack = _apply_tag(stack, text, tag_start, i + 1)
            i += 1
            continue
        if ch == ";" or not (ch.isalnum() or ch in "#"):
            state = "text"
            if ch == ";":
                i += 1
            continue
        i += 1
    if last == start and start < len(text):
        last = start + 1
        last_stack = _stack_at(text, start, last, init)
    return last, last_stack


def _collect_fence(lines: list[str], start: int) -> tuple[str, int]:
    body: list[str] = []
    i = start
    while i < len(lines):
        if lines[i].strip().startswith("```"):
            return "\n".join(body), i + 1
        body.append(lines[i])
        i += 1
    return "\n".join(body), i


def _render_fence(lang: str, body: str) -> str:
    escaped = escape(body)
    lang = _LANG.sub("", lang or "")
    if lang:
        return f'<pre><code class="language-{lang}">{escaped}</code></pre>'
    return f"<pre><code>{escaped}</code></pre>"


def _is_table_start(lines: list[str], i: int) -> bool:
    if i >= len(lines) or "|" not in lines[i]:
        return False
    # A table is a pipe line followed by a separator or another pipe line.
    if i + 1 < len(lines) and (_TABLE_SEP.match(lines[i + 1]) or "|" in lines[i + 1]):
        # Don't treat markdown links-only lines with a single |? Links use () not always |
        return lines[i].count("|") >= 1 and not _UL.match(lines[i])
    return False


def _collect_table(lines: list[str], start: int) -> tuple[list[str], int]:
    block = []
    i = start
    while i < len(lines) and "|" in lines[i] and not _HEADING.match(lines[i]):
        block.append(lines[i])
        i += 1
    return block, i


def _split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def _render_table(rows: list[str]) -> str:
    parsed = [_split_row(r) for r in rows if not _TABLE_SEP.match(r)]
    parsed = [r for r in parsed if any(cell != "" for cell in r)]
    if not parsed:
        return ""
    width = max(len(r) for r in parsed)
    for r in parsed:
        while len(r) < width:
            r.append("")
    # Compact tables (2 columns, short cells) become tidy bullets; otherwise <pre>.
    cells = [c for r in parsed for c in r]
    if width == 2 and all(len(c) <= 40 for c in cells) and len(parsed) <= 8:
        lines = []
        start = 1 if _looks_like_header(parsed) else 0
        for r in parsed[start:]:
            left, right = r[0], r[1]
            if left and right:
                lines.append(f"• {_inline(left)}: {_inline(right)}")
            elif left or right:
                lines.append(f"• {_inline(left or right)}")
        return "\n".join(lines)
    # Monospace pre table. Use already-escaped plain (no inline tags in pre).
    plain_rows = [[strip_markdown(c).replace("\n", " ") for c in r] for r in parsed]
    col_w = [max(len(r[c]) for r in plain_rows) for c in range(width)]
    rendered = []
    for idx, r in enumerate(plain_rows):
        rendered.append("  ".join(r[c].ljust(col_w[c]) for c in range(width)))
        if idx == 0 and _looks_like_header(parsed):
            rendered.append("  ".join("-" * col_w[c] for c in range(width)))
    return "<pre>" + escape("\n".join(rendered)) + "</pre>"


def _looks_like_header(parsed: list[list[str]]) -> bool:
    return len(parsed) >= 2


def _collect_quote(lines: list[str], start: int) -> tuple[list[str], int]:
    body: list[str] = []
    i = start
    while i < len(lines):
        m = _QUOTE.match(lines[i])
        if not m:
            break
        body.append(m.group(1))
        i += 1
    return body, i


def _indent_level(ws: str) -> int:
    spaces = len(ws.replace("\t", "    "))
    return spaces // 2 if spaces else 0


def _render_bullet(ws: str, content: str) -> str:
    level = _indent_level(ws)
    return f"{'  ' * level}• {_inline(content)}"


def _inline(text: str) -> str:
    """Escape, then apply inline markdown (code, links, bold/italic/strike)."""
    if not text:
        return ""
    # Images first so they don't become italic noise; keep alt as a link if url.
    def image(m: re.Match) -> str:
        alt, url = m.group(1), m.group(2)
        label = alt or url
        return f"[{label}]({url})"
    text = _IMAGE.sub(image, text)

    # Extract inline code (unescaped) so emphasis inside backticks is literal.
    codes: list[str] = []

    def save_code(m: re.Match) -> str:
        codes.append(m.group(1))
        return f"\x00C{len(codes) - 1}\x00"

    text = _CODE.sub(save_code, text)

    links: list[tuple[str, str]] = []

    def save_link(m: re.Match) -> str:
        links.append((m.group(1), m.group(2)))
        return f"\x00L{len(links) - 1}\x00"

    text = _LINK.sub(save_link, text)

    # Remaining text is literal: escape first, then wrap emphasis.
    text = escape(text)

    def bold_italic(m: re.Match) -> str:
        return f"<b><i>{m.group(1)}</i></b>"

    def bold(m: re.Match) -> str:
        return f"<b>{m.group(1) or m.group(2)}</b>"

    text = _BOLD_ITALIC.sub(bold_italic, text)
    text = _BOLD.sub(bold, text)
    text = _STRIKE.sub(lambda m: f"<s>{m.group(1)}</s>", text)
    text = _ITALIC_STAR.sub(lambda m: f"<i>{m.group(1)}</i>", text)
    text = _ITALIC_UND.sub(lambda m: f"<i>{m.group(1)}</i>", text)

    # Restore links; link text may itself have been escaped/emphasized before
    # extraction? We extracted before escape, so re-run inline on the label
    # without recursing into more links: escape + emphasis only.
    def restore_link(m: re.Match) -> str:
        label, url = links[int(m.group(1))]
        # Label may contain backticks already extracted? Unlikely inside [].
        return f'<a href="{escape_attr(url)}">{_inline_simple(label)}</a>'

    text = re.sub(r"\x00L(\d+)\x00", restore_link, text)

    def restore_code(m: re.Match) -> str:
        return f"<code>{escape(codes[int(m.group(1))])}</code>"

    text = re.sub(r"\x00C(\d+)\x00", restore_code, text)
    return text


def _inline_simple(text: str) -> str:
    """Escape + bold/italic/strike/code, no links (for link labels)."""
    codes: list[str] = []

    def save_code(m: re.Match) -> str:
        codes.append(m.group(1))
        return f"\x00C{len(codes) - 1}\x00"

    text = _CODE.sub(save_code, text)
    text = escape(text)
    text = _BOLD_ITALIC.sub(lambda m: f"<b><i>{m.group(1)}</i></b>", text)
    text = _BOLD.sub(lambda m: f"<b>{m.group(1) or m.group(2)}</b>", text)
    text = _STRIKE.sub(lambda m: f"<s>{m.group(1)}</s>", text)
    text = _ITALIC_STAR.sub(lambda m: f"<i>{m.group(1)}</i>", text)
    text = _ITALIC_UND.sub(lambda m: f"<i>{m.group(1)}</i>", text)
    text = re.sub(r"\x00C(\d+)\x00", lambda m: f"<code>{escape(codes[int(m.group(1))])}</code>", text)
    return text
