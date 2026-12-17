from __future__ import annotations

import re
from pathlib import Path
from typing import Any

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_ultra.page_map import load_page_map, resolve_printed_page


CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
CHINESE_UNITS = {"十": 10, "百": 100, "千": 1000}
PAGE_TOKEN_CORE_RE = r"[0-9零〇一二两三四五六七八九十百千]{1,10}"
PAGE_TOKEN_WRAPPER_RE = re.compile(
    rf"^(?:"
    rf"\(\s*(?P<paren>{PAGE_TOKEN_CORE_RE})\s*\)"
    rf"|\[\s*(?P<brack>{PAGE_TOKEN_CORE_RE})\s*\]"
    rf"|（\s*(?P<cparen>{PAGE_TOKEN_CORE_RE})\s*）"
    rf"|【\s*(?P<cbrack>{PAGE_TOKEN_CORE_RE})\s*】"
    rf"|(?P<plain>{PAGE_TOKEN_CORE_RE})"
    rf")$"
)
TOC_LINE_RE = re.compile(
    rf"^(?P<title>.*?)(?:\s*\|\s*|\.{2,}|…+|\s+)"
    rf"(?P<page>(?:"
    rf"\(\s*{PAGE_TOKEN_CORE_RE}\s*\)"
    rf"|\[\s*{PAGE_TOKEN_CORE_RE}\s*\]"
    rf"|（\s*{PAGE_TOKEN_CORE_RE}\s*）"
    rf"|【\s*{PAGE_TOKEN_CORE_RE}\s*】"
    rf"|{PAGE_TOKEN_CORE_RE}"
    rf")\??)\s*$"
)


def chinese_num_to_int(s: str) -> int | None:
    s = s.strip()
    if not s:
        return None

    if all(ch in CHINESE_DIGITS for ch in s):
        value = 0
        for ch in s:
            value = value * 10 + CHINESE_DIGITS[ch]
        return value

    total = 0
    cur = 0
    used_unit = False
    for ch in s:
        if ch in CHINESE_DIGITS:
            cur = CHINESE_DIGITS[ch]
        elif ch in CHINESE_UNITS:
            used_unit = True
            if cur == 0:
                cur = 1
            total += cur * CHINESE_UNITS[ch]
            cur = 0
        else:
            return None
    if used_unit:
        total += cur
        return total
    return None


def _unwrap_page_token(token: str) -> str:
    token = (token or "").strip()
    token = re.sub(r"[?？]+$", "", token).strip()
    m = PAGE_TOKEN_WRAPPER_RE.fullmatch(token)
    if not m:
        return token
    for name in ("paren", "brack", "cparen", "cbrack", "plain"):
        inner = m.group(name)
        if inner:
            return inner
    return token


def parse_page_token(token: str) -> int | None:
    inner = _unwrap_page_token(token)
    if not inner:
        return None
    if inner.isdigit():
        return int(inner)
    return chinese_num_to_int(inner)


def parse_toc_markdown(toc_md_path: Path) -> list[tuple[int, str, int]]:
    text = toc_md_path.read_text(encoding="utf-8", errors="ignore")
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        raw = line.rstrip("\n")
        if not raw.strip() or raw.strip().startswith("```"):
            continue
        leading = len(raw) - len(raw.lstrip(" "))
        level = leading // 2 + 1
        s = raw.strip()
        s = re.sub(r"^[-*+]\s+", "", s)
        s = re.sub(r"^\d+\.\s+", "", s)

        m = TOC_LINE_RE.search(s)
        if not m:
            title = s.strip(" .-·…|")
            page = None
        else:
            title = m.group("title").strip(" .-·…|")
            page = parse_page_token(m.group("page"))
        if not title:
            continue
        rows.append({"level": level, "title": title, "page": page})

    items: list[tuple[int, str, int]] = []
    for i, row in enumerate(rows):
        page = row["page"]
        if page is None:
            for child in rows[i + 1:]:
                if int(child["level"]) <= int(row["level"]):
                    break
                if child["page"] is not None:
                    page = child["page"]
                    break
        if page is None:
            continue
        items.append((int(row["level"]), str(row["title"]), int(page)))
    return items


_FIRST_BODY_CHAPTER_RE = re.compile(
    r"^(?:第\s*[1一]\s*[章篇部卷单元]|(?:Chapter|Part|Unit)\s+(?:1|I|One)\b)",
    re.I,
)
_FRONT_MATTER_TITLE_RE = re.compile(
    r"(?:前言|序言|自序|译者序|中文版序|原书序|致谢|导言|导读|凡例|序|Preface|Foreword|Acknowledgments?|Prologue)",
    re.I,
)


def apply_toc(
    pdf_path: Path,
    toc_items: list[tuple[int, str, int]],
    output_pdf: Path,
    offset: int,
    page_map_path: Path | None = None,
) -> None:
    page_map = load_page_map(page_map_path) if page_map_path and page_map_path.exists() else None
    body_start_phys = (
        int(page_map["body_start_physical_page"])
        if page_map and isinstance(page_map.get("body_start_physical_page"), int)
        else max(1, int(offset) + 1)
    )

    def _resolve_body_phys(printed_page: int) -> int:
        resolved = resolve_printed_page(page_map, int(printed_page)) if page_map else None
        if resolved is None:
            resolved = int(printed_page) + int(offset)
        return resolved

    first_body_idx: int | None = None
    first_body_phys: int | None = None
    for idx, (_lvl, title, printed_page) in enumerate(toc_items):
        if _FIRST_BODY_CHAPTER_RE.search(title.strip()):
            first_body_idx = idx
            first_body_phys = _resolve_body_phys(int(printed_page))
            break

    doc = fitz.open(pdf_path)
    try:
        toc_for_pdf: list[list[Any]] = []
        prev_level = 1
        first_item = True
        max_pages = doc.page_count
        for idx, (level, title, printed_page) in enumerate(toc_items):
            safe_level = max(1, int(level))
            if first_item:
                safe_level = 1
                first_item = False
            elif safe_level > prev_level + 1:
                safe_level = prev_level + 1
            physical_page = _resolve_body_phys(int(printed_page))
            # Prevent front-matter items (e.g. 前言 | 20) from jumping after Chapter 1 via body offset
            if (
                first_body_idx is not None
                and first_body_phys is not None
                and idx < first_body_idx
                and _FRONT_MATTER_TITLE_RE.search(title.strip())
                and physical_page >= first_body_phys
                and body_start_phys > 1
            ):
                physical_page = min(body_start_phys - 1, max(1, int(printed_page)))
            if not (1 <= physical_page <= max_pages):
                continue
            toc_for_pdf.append([safe_level, title, physical_page])
            prev_level = safe_level
        doc.set_toc(toc_for_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc.save(output_pdf)
    finally:
        doc.close()
