#!/usr/bin/env python3
"""Render Makemore lecture Markdown slides into self-contained offline HTML.

Usage:
  uv run python 02-makemore/scripts/render_slides.py
  uv run python 02-makemore/scripts/render_slides.py 02-makemore/01-bigram/slides.md
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path


COURSE_DIR = Path(__file__).resolve().parent.parent
DIAGRAM_LANGS = {"text", "txt", "ascii", "diagram", "plaintext"}

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*([A-Za-z0-9_+-]*)\s*$")
HEADING_RE = re.compile(r"^(#{1,4})\s+(.*?)(?:\s+\{#([A-Za-z0-9_-]+)\})?\s*$")
UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
OL_RE = re.compile(r"^(\s*)\d+\.\s+(.*)$")
TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
HR_RE = re.compile(r"^\s*(?:\*{3,}|_{3,})\s*$")

INLINE_RE = re.compile(
  r"`([^`]+)`"
  r"|\[([^\]]+)\]\(([^)]+)\)"
  r"|\*\*\*(.+?)\*\*\*"
  r"|\*\*(.+?)\*\*"
  r"|(?<!\*)\*([^*]+?)\*(?!\*)"
  r"|~~(.+?)~~"
)


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
  """Extract simple YAML frontmatter key/value pairs from the top of text."""
  lines = text.splitlines()
  if not lines or lines[0].strip() != "---":
    return {}, text

  end_idx = None
  for i in range(1, len(lines)):
    if lines[i].strip() == "---":
      end_idx = i
      break

  if end_idx is None:
    return {}, text

  meta: dict[str, str] = {}
  for line in lines[1:end_idx]:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or ":" not in stripped:
      continue
    key, value = stripped.split(":", 1)
    key = key.strip()
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
      value = value[1:-1]
    meta[key] = value

  body = "\n".join(lines[end_idx + 1 :])
  return meta, body


def split_slides(body: str) -> list[str]:
  """Split markdown body on standalone '---' lines outside fenced code blocks."""
  slides: list[list[str]] = [[]]
  in_fence = False
  fence_char = ""
  fence_len = 0

  for line in body.splitlines():
    fence_match = FENCE_RE.match(line)
    if fence_match:
      marker = fence_match.group(1)
      if not in_fence:
        in_fence = True
        fence_char = marker[0]
        fence_len = len(marker)
      elif marker[0] == fence_char and len(marker) >= fence_len and not fence_match.group(2):
        in_fence = False
        fence_char = ""
        fence_len = 0
      slides[-1].append(line)
      continue

    if not in_fence and line.strip() == "---":
      slides.append([])
      continue

    slides[-1].append(line)

  result = ["\n".join(chunk).strip() for chunk in slides]
  return [chunk for chunk in result if chunk]


def render_inline(text: str) -> str:
  """Render inline Markdown (code, links, bold, italic, strike) safely."""
  out: list[str] = []
  last = 0
  for match in INLINE_RE.finditer(text):
    if match.start() > last:
      out.append(html.escape(text[last : match.start()]))

    code_span, link_text, link_href, bold_italic, bold, italic, strike = match.groups()
    if code_span is not None:
      out.append(f"<code>{html.escape(code_span)}</code>")
    elif link_text is not None and link_href is not None:
      href = html.escape(link_href.strip(), quote=True)
      inner = render_inline(link_text)
      target = ' target="_blank" rel="noopener noreferrer"' if href.startswith(("http://", "https://")) else ""
      out.append(f'<a href="{href}"{target}>{inner}</a>')
    elif bold_italic is not None:
      out.append(f"<strong><em>{render_inline(bold_italic)}</em></strong>")
    elif bold is not None:
      out.append(f"<strong>{render_inline(bold)}</strong>")
    elif italic is not None:
      out.append(f"<em>{render_inline(italic)}</em>")
    elif strike is not None:
      out.append(f"<del>{render_inline(strike)}</del>")

    last = match.end()

  if last < len(text):
    out.append(html.escape(text[last:]))
  return "".join(out)


def parse_table_row(line: str) -> list[str]:
  stripped = line.strip()
  if stripped.startswith("|"):
    stripped = stripped[1:]
  if stripped.endswith("|") and not stripped.endswith(r"\|"):
    stripped = stripped[:-1]
  cells = re.split(r"(?<!\\)\|", stripped)
  return [cell.replace(r"\|", "|").strip() for cell in cells]


def parse_table_alignments(sep_line: str) -> list[str]:
  cells = parse_table_row(sep_line)
  aligns: list[str] = []
  for cell in cells:
    c = cell.strip()
    if c.startswith(":") and c.endswith(":"):
      aligns.append("center")
    elif c.endswith(":"):
      aligns.append("right")
    else:
      aligns.append("left")
  return aligns


def is_table_start(lines: list[str], idx: int) -> bool:
  if idx + 1 >= len(lines):
    return False
  if "|" not in lines[idx]:
    return False
  if not TABLE_SEP_RE.match(lines[idx + 1]):
    return False
  return "|" in lines[idx + 1] or "-" in lines[idx + 1]


def strip_markdown_plain(text: str) -> str:
  text = re.sub(r"`([^`]+)`", r"\1", text)
  text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
  text = re.sub(r"[*_~]+", "", text)
  return text.strip()


def render_blocks(markdown_text: str) -> tuple[str, str]:
  """Render a slide's Markdown blocks into HTML and return (html, title)."""
  lines = markdown_text.splitlines()
  n = len(lines)
  i = 0
  chunks: list[str] = []
  slide_title = ""

  while i < n:
    line = lines[i]
    stripped = line.strip()

    if not stripped:
      i += 1
      continue

    # Fenced code / ASCII diagram block
    fence_match = FENCE_RE.match(line)
    if fence_match:
      marker = fence_match.group(1)
      lang = fence_match.group(2).lower()
      fence_char = marker[0]
      fence_len = len(marker)
      i += 1
      code_lines: list[str] = []
      while i < n:
        close_match = FENCE_RE.match(lines[i])
        if (
          close_match
          and close_match.group(1)[0] == fence_char
          and len(close_match.group(1)) >= fence_len
          and not close_match.group(2)
        ):
          i += 1
          break
        code_lines.append(lines[i])
        i += 1

      escaped = html.escape("\n".join(code_lines))
      if lang in DIAGRAM_LANGS:
        chunks.append(
          '<figure class="diagram-box">'
          f'<pre class="diagram-pre"><code>{escaped}</code></pre>'
          "</figure>"
        )
      else:
        badge = f'<span class="code-lang">{html.escape(lang)}</span>' if lang else ""
        lang_cls = f' class="language-{html.escape(lang)}"' if lang else ""
        chunks.append(
          f'<div class="code-block">{badge}<pre><code{lang_cls}>{escaped}</code></pre></div>'
        )
      continue

    # Headings (# to ####)
    heading_match = HEADING_RE.match(line)
    if heading_match:
      level = len(heading_match.group(1))
      raw_heading = heading_match.group(2).strip()
      anchor_id = heading_match.group(3)
      if not slide_title:
        slide_title = strip_markdown_plain(raw_heading)
      id_attr = f' id="{html.escape(anchor_id, quote=True)}"' if anchor_id else ""
      chunks.append(f"<h{level}{id_attr}>{render_inline(raw_heading)}</h{level}>")
      i += 1
      continue

    # Horizontal rule inside slide (*** or ___)
    if HR_RE.match(line):
      chunks.append('<hr class="slide-rule">')
      i += 1
      continue

    # Blockquote (insight callout)
    if stripped.startswith(">"):
      bq_lines: list[str] = []
      while i < n and lines[i].strip().startswith(">"):
        content = lines[i].strip()[1:]
        if content.startswith(" "):
          content = content[1:]
        bq_lines.append(content)
        i += 1
      # Split blockquote into paragraphs on empty lines
      paragraphs: list[list[str]] = [[]]
      for bl in bq_lines:
        if not bl.strip():
          if paragraphs[-1]:
            paragraphs.append([])
        else:
          paragraphs[-1].append(bl.strip())
      inner_html = "".join(
        f"<p>{render_inline(' '.join(p))}</p>" for p in paragraphs if p
      )
      chunks.append(f'<blockquote class="callout">{inner_html}</blockquote>')
      continue

    # Table
    if is_table_start(lines, i):
      headers = parse_table_row(lines[i])
      aligns = parse_table_alignments(lines[i + 1])
      i += 2
      rows: list[list[str]] = []
      while i < n and lines[i].strip() and "|" in lines[i]:
        rows.append(parse_table_row(lines[i]))
        i += 1

      thead_cells = []
      for col_idx, cell in enumerate(headers):
        align = aligns[col_idx] if col_idx < len(aligns) else "left"
        thead_cells.append(f'<th style="text-align:{align}">{render_inline(cell)}</th>')
      tbody_rows = []
      for row in rows:
        tds = []
        for col_idx in range(len(headers)):
          cell = row[col_idx] if col_idx < len(row) else ""
          align = aligns[col_idx] if col_idx < len(aligns) else "left"
          tds.append(f'<td style="text-align:{align}">{render_inline(cell)}</td>')
        tbody_rows.append(f"<tr>{''.join(tds)}</tr>")

      chunks.append(
        '<div class="table-wrap"><table>'
        f"<thead><tr>{''.join(thead_cells)}</tr></thead>"
        f"<tbody>{''.join(tbody_rows)}</tbody>"
        "</table></div>"
      )
      continue

    # Unordered list
    if UL_RE.match(line):
      items: list[str] = []
      while i < n:
        m = UL_RE.match(lines[i])
        if m:
          items.append(m.group(2).strip())
          i += 1
        elif lines[i].startswith("  ") and lines[i].strip() and not OL_RE.match(lines[i]):
          items[-1] += " " + lines[i].strip()
          i += 1
        else:
          break
      li_html = "".join(f"<li>{render_inline(item)}</li>" for item in items)
      chunks.append(f"<ul>{li_html}</ul>")
      continue

    # Ordered list
    if OL_RE.match(line):
      items = []
      while i < n:
        m = OL_RE.match(lines[i])
        if m:
          items.append(m.group(2).strip())
          i += 1
        elif lines[i].startswith("  ") and lines[i].strip() and not UL_RE.match(lines[i]):
          items[-1] += " " + lines[i].strip()
          i += 1
        else:
          break
      li_html = "".join(f"<li>{render_inline(item)}</li>" for item in items)
      chunks.append(f"<ol>{li_html}</ol>")
      continue

    # Paragraph
    para_lines: list[str] = []
    while i < n:
      cur = lines[i]
      if (
        not cur.strip()
        or FENCE_RE.match(cur)
        or HEADING_RE.match(cur)
        or HR_RE.match(cur)
        or cur.strip().startswith(">")
        or UL_RE.match(cur)
        or OL_RE.match(cur)
        or is_table_start(lines, i)
      ):
        break
      para_lines.append(cur.strip())
      i += 1
    if para_lines:
      para_text = " ".join(para_lines)
      if not slide_title:
        plain = strip_markdown_plain(para_text)
        slide_title = plain[:34] + ("…" if len(plain) > 34 else "")
      chunks.append(f"<p>{render_inline(para_text)}</p>")

  return "\n".join(chunks), slide_title


def build_html(markdown_text: str, fallback_title: str = "Lecture Slides") -> str:
  """Compile a Markdown slide deck into a complete offline HTML document."""
  meta, body = parse_frontmatter(markdown_text)
  raw_slides = split_slides(body)

  lang = meta.get("lang", "zh-CN")
  course = meta.get("course", "02 · Makemore")
  lecture = meta.get("lecture", "")
  title = meta.get("title", "")
  subtitle = meta.get("subtitle", "")

  rendered_slides: list[dict[str, str]] = []

  if title:
    badge_parts = [p for p in (course, lecture) if p]
    badge_html = (
      f'<div class="cover-eyebrow">{html.escape(" · ".join(badge_parts))}</div>'
      if badge_parts
      else ""
    )
    subtitle_html = (
      f'<p class="cover-subtitle">{render_inline(subtitle)}</p>' if subtitle else ""
    )
    cover_html = (
      '<div class="cover-content">'
      f"{badge_html}"
      f'<h1 class="cover-title">{render_inline(title)}</h1>'
      f"{subtitle_html}"
      '<div class="cover-meta">'
      f'<span class="cover-pill">共 {len(raw_slides) + 1} 页讲义</span>'
      '<span class="cover-pill">支持 幻灯片模式 / 讲义滚动模式 切换</span>'
      "</div>"
      "</div>"
    )
    rendered_slides.append(
      {
        "title": strip_markdown_plain(title),
        "html": cover_html,
        "kind": "cover",
      }
    )

  for idx, slide_md in enumerate(raw_slides, start=1):
    slide_html, slide_title = render_blocks(slide_md)
    if not slide_title:
      slide_title = f"第 {idx} 节"
    rendered_slides.append(
      {
        "title": slide_title,
        "html": slide_html,
        "kind": "content",
      }
    )

  if not rendered_slides:
    rendered_slides.append(
      {
        "title": fallback_title,
        "html": f"<h1>{html.escape(fallback_title)}</h1>",
        "kind": "content",
      }
    )

  doc_title = title or rendered_slides[0]["title"] or fallback_title
  total = len(rendered_slides)

  outline_items = []
  slide_sections = []
  for idx, slide in enumerate(rendered_slides):
    num = idx + 1
    active_cls = " is-active" if idx == 0 else ""
    kind_cls = " slide-cover" if slide["kind"] == "cover" else ""
    outline_items.append(
      f'<button type="button" class="outline-item{active_cls}" data-slide="{idx}">'
      f'<span class="outline-num">{num:02d}</span>'
      f'<span class="outline-text">{html.escape(slide["title"])}</span>'
      "</button>"
    )
    slide_sections.append(
      f'<section class="slide{kind_cls}{active_cls}" id="slide-{num}" data-index="{idx}">'
      '<div class="slide-inner">'
      f'<div class="slide-kicker"><span>{html.escape(course)}</span>'
      f'<span>{num} / {total}</span></div>'
      f'<div class="slide-body">{slide["html"]}</div>'
      "</div>"
      "</section>"
    )

  topbar_meta = " · ".join(p for p in (course, lecture) if p)

  return f"""<!DOCTYPE html>
<html lang="{html.escape(lang, quote=True)}" data-mode="deck">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(doc_title)}</title>
<style>
  :root {{
    --bg: #f6f3ec;
    --surface: #fffdf9;
    --surface-muted: #f2ede3;
    --ink: #1e2328;
    --ink-soft: #545c65;
    --ink-faint: #7c848d;
    --border: #e3dccf;
    --border-strong: #cfc5b4;
    --accent: #244872;
    --accent-soft: #eaf0f7;
    --warm: #b5541a;
    --warm-soft: #fbf1e8;
    --code-bg: #1e242c;
    --code-ink: #edf1f5;
    --diagram-bg: #f9f6ee;
    --shadow: 0 14px 36px rgba(34, 28, 18, 0.08), 0 2px 8px rgba(34, 28, 18, 0.04);
    --font-sans: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans SC", system-ui, -apple-system, sans-serif;
    --font-mono: "JetBrains Mono", "SF Mono", "Menlo", "Monaco", "Consolas", "PingFang SC", monospace;
    --topbar-h: 56px;
  }}

  * {{
    box-sizing: border-box;
  }}

  html, body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    line-height: 1.75;
    -webkit-font-smoothing: antialiased;
  }}

  /* Progress bar */
  .progress-track {{
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: rgba(36, 72, 114, 0.12);
    z-index: 50;
  }}
  .progress-fill {{
    height: 100%;
    width: {100 / total:.2f}%;
    background: linear-gradient(90deg, var(--accent), var(--warm));
    transition: width 0.22s ease;
  }}

  /* Top bar */
  .topbar {{
    position: fixed;
    top: 3px;
    left: 0;
    right: 0;
    height: var(--topbar-h);
    background: rgba(255, 253, 249, 0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 18px;
    gap: 12px;
    z-index: 40;
  }}
  .topbar-left, .topbar-right {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }}
  .brand-title {{
    font-size: 14px;
    font-weight: 600;
    color: var(--ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .brand-meta {{
    font-size: 12px;
    color: var(--ink-faint);
    white-space: nowrap;
  }}
  @media (max-width: 720px) {{
    .brand-meta {{ display: none; }}
  }}

  .btn {{
    appearance: none;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 13px;
    font-weight: 500;
    padding: 6px 12px;
    border-radius: 8px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    white-space: nowrap;
  }}
  .btn:hover {{
    background: var(--surface-muted);
    border-color: var(--accent);
  }}
  .btn:disabled {{
    opacity: 0.42;
    cursor: not-allowed;
  }}
  .btn-primary {{
    background: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
  }}
  .btn-primary:hover {{
    background: #1c3a5d;
    border-color: #1c3a5d;
  }}

  .counter {{
    font-size: 13px;
    font-variant-numeric: tabular-nums;
    color: var(--ink-soft);
    padding: 0 6px;
    min-width: 58px;
    text-align: center;
  }}

  /* Outline drawer */
  .drawer-backdrop {{
    position: fixed;
    inset: 0;
    background: rgba(20, 22, 25, 0.28);
    z-index: 44;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s ease;
  }}
  .drawer-backdrop.is-open {{
    opacity: 1;
    pointer-events: auto;
  }}
  .outline-drawer {{
    position: fixed;
    top: calc(var(--topbar-h) + 3px);
    left: 0;
    bottom: 0;
    width: min(320px, 86vw);
    background: var(--surface);
    border-right: 1px solid var(--border);
    box-shadow: 10px 0 30px rgba(0, 0, 0, 0.08);
    transform: translateX(-100%);
    transition: transform 0.22s ease;
    z-index: 45;
    display: flex;
    flex-direction: column;
  }}
  .outline-drawer.is-open {{
    transform: translateX(0);
  }}
  .outline-header {{
    padding: 14px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 13px;
    font-weight: 600;
    color: var(--ink-soft);
  }}
  .outline-list {{
    overflow-y: auto;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .outline-item {{
    appearance: none;
    border: 1px solid transparent;
    background: transparent;
    text-align: left;
    padding: 8px 10px;
    border-radius: 8px;
    cursor: pointer;
    display: flex;
    align-items: baseline;
    gap: 10px;
    font-family: var(--font-sans);
    font-size: 13px;
    line-height: 1.45;
    color: var(--ink-soft);
    transition: background 0.14s ease, color 0.14s ease;
  }}
  .outline-item:hover {{
    background: var(--surface-muted);
    color: var(--ink);
  }}
  .outline-item.is-active {{
    background: var(--accent-soft);
    border-color: rgba(36, 72, 114, 0.22);
    color: var(--accent);
    font-weight: 600;
  }}
  .outline-num {{
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--ink-faint);
    flex-shrink: 0;
  }}
  .outline-item.is-active .outline-num {{
    color: var(--accent);
  }}

  /* Main stage */
  .stage {{
    padding-top: calc(var(--topbar-h) + 26px);
    padding-bottom: 84px;
    padding-left: 20px;
    padding-right: 20px;
    min-height: 100vh;
  }}

  /* Deck Mode */
  html[data-mode="deck"] .stage {{
    display: flex;
    align-items: flex-start;
    justify-content: center;
  }}
  html[data-mode="deck"] .slides-container {{
    width: 100%;
    max-width: 960px;
  }}
  html[data-mode="deck"] .slide {{
    display: none;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    box-shadow: var(--shadow);
    min-height: min(74vh, 660px);
    padding: 36px 48px 44px;
    animation: slideFade 0.18s ease;
  }}
  html[data-mode="deck"] .slide.is-active {{
    display: block;
  }}
  html[data-mode="deck"] .slide-cover {{
    display: none;
  }}
  html[data-mode="deck"] .slide-cover.is-active {{
    display: flex;
    align-items: center;
  }}
  html[data-mode="deck"] .slide-cover .slide-inner {{
    width: 100%;
  }}
  @keyframes slideFade {{
    from {{ opacity: 0.4; transform: translateY(4px); }}
    to {{ opacity: 1; transform: translateY(0); }}
  }}

  /* Scroll Mode */
  html[data-mode="scroll"] .deck-only {{
    display: none !important;
  }}
  html[data-mode="scroll"] .slides-container {{
    width: 100%;
    max-width: 840px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 24px;
  }}
  html[data-mode="scroll"] .slide {{
    display: block;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: 0 4px 16px rgba(34, 28, 18, 0.04);
    padding: 30px 40px 36px;
    scroll-margin-top: calc(var(--topbar-h) + 18px);
  }}

  @media (max-width: 680px) {{
    html[data-mode="deck"] .slide,
    html[data-mode="scroll"] .slide {{
      padding: 22px 20px 26px;
      border-radius: 12px;
    }}
  }}

  /* Slide internal layout */
  .slide-kicker {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: var(--ink-faint);
    letter-spacing: 0.02em;
    padding-bottom: 12px;
    margin-bottom: 20px;
    border-bottom: 1px solid var(--border);
  }}

  .cover-content {{
    padding: 28px 0 12px;
  }}
  .cover-eyebrow {{
    display: inline-block;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: var(--warm);
    background: var(--warm-soft);
    border: 1px solid rgba(181, 84, 26, 0.22);
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 18px;
  }}
  .cover-title {{
    font-size: clamp(28px, 4vw, 40px);
    line-height: 1.25;
    margin: 0 0 14px;
    color: var(--ink);
    letter-spacing: -0.01em;
  }}
  .cover-subtitle {{
    font-size: 18px;
    line-height: 1.6;
    color: var(--ink-soft);
    margin: 0 0 28px;
    max-width: 680px;
  }}
  .cover-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .cover-pill {{
    font-size: 12px;
    color: var(--ink-soft);
    background: var(--surface-muted);
    border: 1px solid var(--border);
    padding: 4px 11px;
    border-radius: 6px;
  }}

  /* Typography */
  .slide-body h1 {{
    font-size: 27px;
    line-height: 1.32;
    margin: 0 0 16px;
    color: var(--ink);
    letter-spacing: -0.01em;
  }}
  .slide-body h2 {{
    font-size: 21px;
    line-height: 1.38;
    margin: 24px 0 12px;
    color: var(--accent);
  }}
  .slide-body h2:first-child {{
    margin-top: 0;
  }}
  .slide-body h3 {{
    font-size: 17px;
    line-height: 1.45;
    margin: 18px 0 8px;
    color: var(--ink);
  }}
  .slide-body h4 {{
    font-size: 15px;
    margin: 14px 0 6px;
    color: var(--ink-soft);
  }}
  .slide-body p {{
    margin: 0 0 14px;
    font-size: 16px;
    color: var(--ink);
  }}
  .slide-body ul, .slide-body ol {{
    margin: 0 0 16px;
    padding-left: 24px;
    font-size: 16px;
  }}
  .slide-body li {{
    margin-bottom: 6px;
  }}
  .slide-body strong {{
    color: #11161b;
    font-weight: 600;
  }}
  .slide-body a {{
    color: var(--accent);
    text-decoration: underline;
    text-decoration-thickness: 1px;
    text-underline-offset: 3px;
  }}
  .slide-body a:hover {{
    color: var(--warm);
  }}
  .slide-body code {{
    font-family: var(--font-mono);
    font-size: 0.88em;
    background: var(--surface-muted);
    border: 1px solid var(--border);
    padding: 1px 6px;
    border-radius: 5px;
    color: #2c3540;
  }}

  /* Callout blockquote */
  .callout {{
    margin: 16px 0;
    padding: 14px 18px;
    background: var(--warm-soft);
    border-left: 4px solid var(--warm);
    border-radius: 0 10px 10px 0;
    color: var(--ink);
  }}
  .callout p:last-child {{
    margin-bottom: 0;
  }}

  /* ASCII Diagram Box */
  .diagram-box {{
    margin: 16px 0;
    padding: 16px 20px;
    background: var(--diagram-bg);
    border: 1px solid var(--border-strong);
    border-radius: 10px;
    overflow-x: auto;
  }}
  .diagram-pre {{
    margin: 0;
    font-family: var(--font-mono);
    font-size: 13.5px;
    line-height: 1.55;
    color: #26313d;
    white-space: pre;
  }}
  .diagram-pre code {{
    background: none;
    border: none;
    padding: 0;
    font-size: inherit;
    color: inherit;
  }}

  /* Code block */
  .code-block {{
    position: relative;
    margin: 16px 0;
    background: var(--code-bg);
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #2e3743;
  }}
  .code-lang {{
    position: absolute;
    top: 8px;
    right: 12px;
    font-family: var(--font-mono);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #9aa7b8;
    background: rgba(255, 255, 255, 0.06);
    padding: 2px 7px;
    border-radius: 4px;
  }}
  .code-block pre {{
    margin: 0;
    padding: 16px 20px;
    overflow-x: auto;
    font-family: var(--font-mono);
    font-size: 13.5px;
    line-height: 1.58;
    color: var(--code-ink);
  }}
  .code-block pre code {{
    background: none;
    border: none;
    padding: 0;
    font-size: inherit;
    color: inherit;
  }}

  /* Tables */
  .table-wrap {{
    margin: 16px 0;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 14.5px;
    background: var(--surface);
  }}
  th, td {{
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }}
  thead th {{
    background: var(--surface-muted);
    font-weight: 600;
    color: var(--ink);
  }}
  tbody tr:last-child td {{
    border-bottom: none;
  }}
  tbody tr:hover td {{
    background: #faf7f0;
  }}

  .slide-rule {{
    border: none;
    border-top: 1px dashed var(--border-strong);
    margin: 20px 0;
  }}

  /* Deck bottom navigation bar */
  .deck-footer {{
    position: fixed;
    bottom: 16px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(255, 253, 249, 0.94);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border-strong);
    border-radius: 999px;
    padding: 6px 10px;
    display: flex;
    align-items: center;
    gap: 8px;
    box-shadow: 0 8px 24px rgba(34, 28, 18, 0.1);
    z-index: 35;
  }}
  .deck-hint {{
    font-size: 12px;
    color: var(--ink-faint);
    padding: 0 8px;
  }}
  @media (max-width: 640px) {{
    .deck-hint {{ display: none; }}
  }}

  @media print {{
    .topbar, .progress-track, .outline-drawer, .drawer-backdrop, .deck-footer {{
      display: none !important;
    }}
    .stage {{
      padding: 0;
    }}
    .slide {{
      display: block !important;
      box-shadow: none !important;
      border: 1px solid #ddd !important;
      page-break-inside: avoid;
      margin-bottom: 18px;
    }}
  }}
</style>
</head>
<body>
  <div class="progress-track"><div class="progress-fill" id="progressFill"></div></div>

  <header class="topbar">
    <div class="topbar-left">
      <button type="button" class="btn" id="outlineToggle" aria-expanded="false" aria-controls="outlineDrawer">目录</button>
      <span class="brand-title">{html.escape(doc_title)}</span>
      <span class="brand-meta">{html.escape(topbar_meta)}</span>
    </div>
    <div class="topbar-right">
      <span class="counter deck-only" id="topCounter">1 / {total}</span>
      <button type="button" class="btn btn-primary" id="modeToggle">切换为讲义滚动模式</button>
    </div>
  </header>

  <div class="drawer-backdrop" id="drawerBackdrop"></div>
  <aside class="outline-drawer" id="outlineDrawer" aria-label="Slide outline">
    <div class="outline-header">
      <span>讲义目录（{total} 页）</span>
      <button type="button" class="btn" id="outlineClose">关闭</button>
    </div>
    <nav class="outline-list" id="outlineList">
      {"".join(outline_items)}
    </nav>
  </aside>

  <main class="stage">
    <div class="slides-container" id="slidesContainer">
      {"".join(slide_sections)}
    </div>
  </main>

  <footer class="deck-footer deck-only" aria-label="Slide navigation">
    <button type="button" class="btn" id="prevBtn">← 上一页</button>
    <span class="counter" id="bottomCounter">1 / {total}</span>
    <button type="button" class="btn" id="nextBtn">下一页 →</button>
    <span class="deck-hint">键盘 ← / → / Space 翻页</span>
  </footer>

<script>
(function () {{
  const root = document.documentElement;
  const slides = Array.from(document.querySelectorAll('.slide'));
  const outlineItems = Array.from(document.querySelectorAll('.outline-item'));
  const progressFill = document.getElementById('progressFill');
  const topCounter = document.getElementById('topCounter');
  const bottomCounter = document.getElementById('bottomCounter');
  const prevBtn = document.getElementById('prevBtn');
  const nextBtn = document.getElementById('nextBtn');
  const modeToggle = document.getElementById('modeToggle');
  const outlineToggle = document.getElementById('outlineToggle');
  const outlineClose = document.getElementById('outlineClose');
  const outlineDrawer = document.getElementById('outlineDrawer');
  const drawerBackdrop = document.getElementById('drawerBackdrop');

  const total = slides.length;
  let current = 0;
  let mode = 'deck';

  function loadSavedMode() {{
    try {{
      const saved = localStorage.getItem('makemore_slides_mode');
      if (saved === 'scroll' || saved === 'deck') return saved;
    }} catch (_) {{}}
    return 'deck';
  }}

  function saveMode(nextMode) {{
    try {{
      localStorage.setItem('makemore_slides_mode', nextMode);
    }} catch (_) {{}}
  }}

  function setDrawer(open) {{
    outlineDrawer.classList.toggle('is-open', open);
    drawerBackdrop.classList.toggle('is-open', open);
    outlineToggle.setAttribute('aria-expanded', String(open));
  }}

  function updateUI() {{
    slides.forEach((el, idx) => el.classList.toggle('is-active', idx === current));
    outlineItems.forEach((el, idx) => el.classList.toggle('is-active', idx === current));
    const label = (current + 1) + ' / ' + total;
    topCounter.textContent = label;
    bottomCounter.textContent = label;
    prevBtn.disabled = current <= 0;
    nextBtn.disabled = current >= total - 1;
    if (mode === 'deck') {{
      const pct = total > 1 ? ((current + 1) / total) * 100 : 100;
      progressFill.style.width = pct.toFixed(2) + '%';
    }}
  }}

  function goTo(index, updateHash) {{
    const clamped = Math.max(0, Math.min(total - 1, index));
    current = clamped;
    updateUI();
    if (mode === 'scroll') {{
      slides[current].scrollIntoView({{ behavior: 'smooth', block: 'start' }});
    }} else {{
      window.scrollTo({{ top: 0, behavior: 'instant' }});
    }}
    if (updateHash !== false) {{
      history.replaceState(null, '', '#slide-' + (current + 1));
    }}
  }}

  function setMode(nextMode) {{
    mode = nextMode;
    root.setAttribute('data-mode', mode);
    modeToggle.textContent = mode === 'deck' ? '切换为讲义滚动模式' : '切换为幻灯片模式';
    saveMode(mode);
    updateUI();
    if (mode === 'scroll') {{
      updateScrollProgress();
      requestAnimationFrame(() => {{
        slides[current].scrollIntoView({{ behavior: 'instant', block: 'start' }});
      }});
    }} else {{
      window.scrollTo({{ top: 0, behavior: 'instant' }});
    }}
  }}

  function updateScrollProgress() {{
    if (mode !== 'scroll') return;
    const doc = document.documentElement;
    const scrollable = doc.scrollHeight - window.innerHeight;
    const pct = scrollable > 0 ? Math.min(100, Math.max(0, (window.scrollY / scrollable) * 100)) : 100;
    progressFill.style.width = pct.toFixed(2) + '%';
  }}

  function jumpToHash(rawHash) {{
    if (!rawHash || rawHash === '#') return false;
    const id = decodeURIComponent(rawHash.slice(1));
    const slideMatch = /^slide-(\\d+)$/.exec(id);
    if (slideMatch) {{
      goTo(parseInt(slideMatch[1], 10) - 1, false);
      return true;
    }}
    const target = document.getElementById(id);
    if (target) {{
      const parentSlide = target.closest('.slide');
      if (parentSlide) {{
        const idx = parseInt(parentSlide.dataset.index || '0', 10);
        goTo(idx, false);
        if (mode === 'scroll') {{
          target.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
        }}
        return true;
      }}
    }}
    return false;
  }}

  prevBtn.addEventListener('click', () => goTo(current - 1));
  nextBtn.addEventListener('click', () => goTo(current + 1));
  modeToggle.addEventListener('click', () => setMode(mode === 'deck' ? 'scroll' : 'deck'));
  outlineToggle.addEventListener('click', () => setDrawer(!outlineDrawer.classList.contains('is-open')));
  outlineClose.addEventListener('click', () => setDrawer(false));
  drawerBackdrop.addEventListener('click', () => setDrawer(false));

  outlineItems.forEach((btn) => {{
    btn.addEventListener('click', () => {{
      const idx = parseInt(btn.dataset.slide || '0', 10);
      setDrawer(false);
      goTo(idx);
    }});
  }});

  document.addEventListener('click', (event) => {{
    const link = event.target.closest('a[href^="#"]');
    if (!link) return;
    const href = link.getAttribute('href');
    if (jumpToHash(href)) {{
      event.preventDefault();
    }}
  }});

  document.addEventListener('keydown', (event) => {{
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const tag = (event.target && event.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;

    if (event.key === 'Escape') {{
      setDrawer(false);
      return;
    }}
    if (mode !== 'deck') return;

    if (event.key === 'ArrowRight' || event.key === 'PageDown' || event.key === ' ') {{
      event.preventDefault();
      goTo(current + 1);
    }} else if (event.key === 'ArrowLeft' || event.key === 'PageUp') {{
      event.preventDefault();
      goTo(current - 1);
    }} else if (event.key === 'Home') {{
      event.preventDefault();
      goTo(0);
    }} else if (event.key === 'End') {{
      event.preventDefault();
      goTo(total - 1);
    }}
  }});

  window.addEventListener('scroll', updateScrollProgress, {{ passive: true }});
  window.addEventListener('hashchange', () => jumpToHash(window.location.hash));

  setMode(loadSavedMode());
  jumpToHash(window.location.hash);
}})();
</script>
</body>
</html>
"""


def render_file(md_path: Path, out_path: Path | None = None) -> Path:
  target = out_path if out_path is not None else md_path.with_suffix(".html")
  source = md_path.read_text(encoding="utf-8")
  html_doc = build_html(source, fallback_title=md_path.parent.name)
  target.write_text(html_doc, encoding="utf-8")
  return target


def discover_slides(course_dir: Path) -> list[Path]:
  return sorted(course_dir.glob("*/slides.md"))


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
    description="Render Makemore lecture Markdown slides to offline HTML."
  )
  parser.add_argument(
    "files",
    nargs="*",
    type=Path,
    help="Optional slides.md paths to render. Defaults to all 02-makemore/*/slides.md.",
  )
  parser.add_argument(
    "-o",
    "--output",
    type=Path,
    default=None,
    help="Optional explicit output path (only valid when rendering a single input file).",
  )
  args = parser.parse_args(argv)

  if args.output is not None and len(args.files) != 1:
    parser.error("--output can only be used with a single input file.")

  targets = args.files if args.files else discover_slides(COURSE_DIR)
  if not targets:
    print(f"No slides.md files found under {COURSE_DIR}")
    return 1

  for md_path in targets:
    if not md_path.is_file():
      print(f"Missing file: {md_path}")
      return 1
    out_path = render_file(md_path, args.output)
    print(f"Rendered {md_path} -> {out_path}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
