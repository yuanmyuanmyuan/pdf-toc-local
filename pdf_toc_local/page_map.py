from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
import numpy as np


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]

PAGE_NO_TOKEN_RE = re.compile(r"(?<!\d)(\d{1,5})(?!\d)")
STRICT_PAGE_NO_RE = re.compile(r"^\s*(?:p\.?|page)?\s*[-.:—–]?\s*(\d{1,5})\s*[-.—–]?\s*$", re.I)

# Strip chapter/section/figure/table prefixes, decimals, ranges, years, and units
_NOISE_PATTERNS = [
    re.compile(r"第\s*[0-9零〇一二两三四五六七八九十百千]+\s*[章节篇部卷讲回条页]"),
    re.compile(r"\b(?:chapter|part|section|fig\.?|figure|table)\s*\d+(?:\.\d+)*", re.I),
    re.compile(r"[图表]\s*\d+(?:\s*[.\-]\s*\d+)*"),
    re.compile(r"\d+\s*\.\s*\d+(?:\s*\.\s*\d+)*"),
    re.compile(r"\d+\s*[-~～—–/／:：]\s*\d+"),
    re.compile(r"(?:18|19|20)\d{2}\s*年"),
    re.compile(
        r"\d+\s*(?:kg|mg|ug|μg|km/h|m/s²|m/s2|m/s|cm/s|mm|cm|km|nm|μm|m²|m2|m³|m3|cm²|cm3|"
        r"Hz|kHz|MHz|GHz|Pa|kPa|MPa|GPa|kcal|cal|mol|mL|ml|dB|hp|"
        r"[°℃℉%‰]|"
        r"千米|厘米|毫米|微米|纳米|英里|海里|英尺|英寸|英亩|公顷|"
        r"小时|分钟|世纪|年代|个月|"
        r"千克|毫克|公斤|毫升|"
        r"美元|万元|亿元)",
        re.I,
    ),
    # Single-char Chinese units/classifiers only when NOT starting a CJK word/title (preserves "14天文学导论", "14人类简史")
    re.compile(
        r"\d+\s*(?:万|亿|米|秒|年|月|日|岁|天|克|吨|斤|升|元|倍|个|条|种|次|人|口|颗|辆|只|号|版)(?![\u4e00-\u9fff])"
    ),
    # Short ASCII unit right after number at word boundary (e.g. "20s", "25m", "100g", "30W", "4h")
    re.compile(r"\d+\s*(?:s|m|g|h|L|N|J|W|V|A|C|K|E)\b"),
]

LEADING_HEADER_PAGE_RE = re.compile(
    r"^\s*(\d{1,4})\s*[·｜|—\-:：\s]*[\u4e00-\u9fffA-Za-z《》（）()\-—·\s]{2,18}\s*$"
)
TRAILING_HEADER_PAGE_RE = re.compile(
    r"^\s*[\u4e00-\u9fffA-Za-z《》（）()\-—·\s]{1,16}?[·｜|—\-:：\s]*(\d{1,4})\s*$"
)
_PROSE_HINT_RE = re.compile(r"(?:已经|大约|可以|如果|因此|由于|但是|然而|正在|运行了|高达|需要|表明)")

MAX_EXPECTED_PAGE_DELTA = 50

# Header and footer strips only (exclude 0.15..0.85 body margins to avoid body numbers)
PAGE_NO_CROP_REGIONS: list[tuple[str, tuple[float, float, float, float], float]] = [
    ("bottom_center", (0.22, 0.85, 0.78, 1.00), 4.2),
    ("bottom_left", (0.00, 0.85, 0.40, 1.00), 3.9),
    ("bottom_right", (0.60, 0.85, 1.00, 1.00), 3.9),
    ("top_left", (0.00, 0.00, 0.40, 0.15), 3.6),
    ("top_right", (0.60, 0.00, 1.00, 0.15), 3.6),
    ("top_center", (0.22, 0.00, 0.78, 0.15), 3.3),
]


def _clean_header_footer_text(text: str) -> str:
    cleaned = text
    for pat in _NOISE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _ocr_array_entries(arr: np.ndarray, ocr) -> list[dict[str, Any]]:
    try:
        result = ocr.ocr(arr, cls=False)
    except TypeError:
        result = ocr.ocr(arr)
    if not result:
        return []

    first = result[0]
    entries: list[dict[str, Any]] = []
    if isinstance(first, dict):
        texts = first.get("rec_texts") or []
        scores = first.get("rec_scores") or []
        boxes = first.get("rec_boxes")
        if boxes is None:
            boxes = first.get("rec_polys") or []
        for i, text in enumerate(texts):
            box = boxes[i] if i < len(boxes) else None
            entries.append({
                "text": str(text).strip(),
                "score": float(scores[i]) if i < len(scores) else 1.0,
                "box": box,
            })
        return entries

    blocks = first if isinstance(first, list) else result
    for item in blocks:
        if item is None or len(item) < 2 or item[1] is None:
            continue
        text = str(item[1][0]).strip()
        score = float(item[1][1]) if len(item[1]) > 1 else 1.0
        entries.append({"text": text, "score": score, "box": item[0]})
    return entries


def _pixmap_to_array(pix: fitz.Pixmap) -> np.ndarray:
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        arr = np.repeat(arr, 3, axis=2)
    return arr


def _ocr_crop_entries(page: fitz.Page, ocr, region: tuple[float, float, float, float], scale: float) -> list[dict[str, Any]]:
    rect = page.rect
    x0, y0, x1, y1 = region
    clip = fitz.Rect(
        rect.x0 + rect.width * x0,
        rect.y0 + rect.height * y0,
        rect.x0 + rect.width * x1,
        rect.y0 + rect.height * y1,
    )
    # Zero-OCR fast path for native text-embedded PDFs
    try:
        words = page.get_text("words", clip=clip) or []
    except Exception:
        words = []
    if words:
        grouped: dict[tuple[int, int], list[tuple[float, float, float, float, str]]] = defaultdict(list)
        for w in words:
            if len(w) >= 7 and str(w[4]).strip():
                grouped[(int(w[5]), int(w[6]))].append((float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip()))
        entries: list[dict[str, Any]] = []
        for _key, items in grouped.items():
            items.sort(key=lambda t: t[0])
            line_text = " ".join(t[4] for t in items).strip()
            if line_text and re.search(r"[\d\u4e00-\u9fffA-Za-z]", line_text):
                entries.append({
                    "text": line_text,
                    "score": 1.0,
                    "box": [min(t[0] for t in items), min(t[1] for t in items), max(t[2] for t in items), max(t[3] for t in items)],
                })
        if entries:
            return entries

    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    return _ocr_array_entries(_pixmap_to_array(pix), ocr)


def recognize_printed_page_no(
    page: fitz.Page,
    *,
    ocr,
    scale: float,
    expected_printed_page: int | None,
    max_printed_page: int,
) -> tuple[int | None, float, list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    crop_scale = max(3.0, scale * 2.4)

    for region_name, region, region_weight in PAGE_NO_CROP_REGIONS:
        entries = _ocr_crop_entries(page, ocr=ocr, region=region, scale=crop_scale)
        for entry in entries:
            raw_text = str(entry["text"]).strip()
            if not raw_text:
                continue

            strict_match = STRICT_PAGE_NO_RE.match(raw_text)
            strict = False
            header_footer = False
            tokens: list[int] = []

            if strict_match:
                tokens = [int(strict_match.group(1))]
                strict = True
            else:
                cleaned = _clean_header_footer_text(raw_text)
                if not cleaned:
                    continue
                strict_after = STRICT_PAGE_NO_RE.match(cleaned)
                if strict_after and len(raw_text) <= 24:
                    tokens = [int(strict_after.group(1))]
                    header_footer = True
                else:
                    lead_m = LEADING_HEADER_PAGE_RE.match(cleaned) if not _PROSE_HINT_RE.search(cleaned) else None
                    trail_m = TRAILING_HEADER_PAGE_RE.match(cleaned) if not _PROSE_HINT_RE.search(cleaned) else None
                    if lead_m and ("left" in region_name or "center" in region_name):
                        tokens = [int(lead_m.group(1))]
                        header_footer = True
                    elif trail_m and ("right" in region_name or "center" in region_name):
                        tokens = [int(trail_m.group(1))]
                        header_footer = True
                    elif (
                        expected_printed_page is not None
                        and len(raw_text) <= 12
                        and not re.search(r"[。？！?!，,；;：:]", raw_text)
                        and not re.match(r"^\d+\s*[.、]", raw_text)
                    ):
                        tokens = [int(m.group(1)) for m in PAGE_NO_TOKEN_RE.finditer(cleaned)]

            if not tokens:
                continue

            for value in tokens:
                if not (1 <= value <= max_printed_page):
                    continue
                expected_score = 0.0
                if expected_printed_page is not None:
                    delta = abs(value - expected_printed_page)
                    if delta > MAX_EXPECTED_PAGE_DELTA:
                        continue
                    expected_score = max(0.0, 5.0 - min(delta, MAX_EXPECTED_PAGE_DELTA) / 10.0)

                text_penalty = 0.0
                if strict:
                    text_penalty = 0.0
                elif header_footer:
                    text_penalty = 0.25
                else:
                    text_penalty = 2.2 + (0.8 if len(tokens) > 1 else 0.0)

                score = region_weight + expected_score + min(float(entry.get("score", 1.0)), 1.0) - text_penalty
                candidates.append({
                    "printed_page": value,
                    "score": round(score, 4),
                    "text": raw_text,
                    "region": region_name,
                    "ocr_score": round(float(entry.get("score", 1.0)), 4),
                    "strict": strict or header_footer,
                    "expected": expected_printed_page,
                })

    if not candidates:
        return None, 0.0, []
    candidates.sort(key=lambda x: x["score"], reverse=True)
    best = candidates[0]
    if not best.get("strict") and float(best["score"]) < 6.0:
        return None, 0.0, candidates[:5]
    return int(best["printed_page"]), float(best["score"]), candidates[:5]


def _fill_linear_candidates(
    observations: dict[int, int | None],
    max_printed_page: int,
) -> tuple[dict[int, list[int]], list[dict[str, int]]]:
    printed_candidates: dict[int, list[int]] = defaultdict(list)
    segments: list[dict[str, int]] = []
    known_points = sorted((p, n) for p, n in observations.items() if n is not None)

    for physical, printed in known_points:
        printed_candidates[printed].append(physical)

    for (left_physical, left_printed), (right_physical, right_printed) in zip(known_points, known_points[1:]):
        physical_span = right_physical - left_physical
        printed_span = right_printed - left_printed
        if physical_span <= 0 or physical_span != printed_span:
            continue
        for step in range(physical_span + 1):
            printed = left_printed + step
            if 1 <= printed <= max_printed_page:
                printed_candidates[printed].append(left_physical + step)
        segments.append({
            "from_physical": left_physical,
            "to_physical": right_physical,
            "from_printed": left_printed,
            "to_printed": right_printed,
            "offset": left_physical - left_printed,
        })
    return printed_candidates, segments


def _dominant_segment_offset(segments: list[dict[str, int]], fallback_offset: int) -> int:
    if not segments:
        return fallback_offset
    weights: dict[int, int] = defaultdict(int)
    for seg in segments:
        span = max(1, int(seg["to_physical"]) - int(seg["from_physical"]))
        weights[int(seg["offset"])] += span
    best_offset, _ = max(weights.items(), key=lambda kv: (kv[1], -abs(kv[0] - fallback_offset)))
    return best_offset


def _interpolate_missing_pages(
    pages: dict[str, int | None],
    *,
    right_printed_page: int,
    total_pages: int,
    default_offset: int,
) -> int:
    known: list[tuple[int, int]] = [
        (p, int(pages[str(p)]))
        for p in range(1, right_printed_page + 1)
        if isinstance(pages.get(str(p)), int)
    ]
    if not known:
        return 0

    filled = 0
    for p in range(1, right_printed_page + 1):
        if pages.get(str(p)) is not None:
            continue
        # Find nearest left and right confirmed neighbors
        left_neighbor: tuple[int, int] | None = None
        right_neighbor: tuple[int, int] | None = None
        for kp, kphys in known:
            if kp < p:
                left_neighbor = (kp, kphys)
            elif kp > p:
                right_neighbor = (kp, kphys)
                break

        if left_neighbor and right_neighbor:
            lp, lphys = left_neighbor
            rp, rphys = right_neighbor
            # Prefer left local offset if it stays strictly below right physical page
            cand = lphys + (p - lp)
            if cand >= rphys:
                cand = rphys - (rp - p)
        elif left_neighbor:
            lp, lphys = left_neighbor
            cand = lphys + (p - lp)
        elif right_neighbor:
            rp, rphys = right_neighbor
            cand = rphys - (rp - p)
        else:
            cand = p + default_offset

        if 1 <= cand <= total_pages:
            pages[str(p)] = cand
            filled += 1
    return filled


def _observe_page(
    doc: fitz.Document,
    *,
    physical_page: int,
    expected_printed_page: int | None,
    total_pages: int,
    ocr,
    scale: float,
    observations: dict[int, int | None],
    candidates_by_physical: dict[str, list[dict[str, Any]]],
    logger: Logger | None,
    force_if_unknown: bool = False,
) -> None:
    if physical_page in observations and not (force_if_unknown and observations[physical_page] is None):
        return
    page = doc.load_page(physical_page - 1)
    max_printed_page = total_pages
    if expected_printed_page is not None:
        max_printed_page = max(max_printed_page, expected_printed_page + MAX_EXPECTED_PAGE_DELTA)
    printed, score, candidates = recognize_printed_page_no(
        page,
        ocr=ocr,
        scale=scale,
        expected_printed_page=expected_printed_page,
        max_printed_page=max_printed_page,
    )
    observations[physical_page] = printed
    candidates_by_physical[str(physical_page)] = candidates
    if logger:
        logger(f"[页码映射] 二分观测物理页 {physical_page}: 印刷页 {printed}, score={score:.2f}")


def _binary_observe_physical_pages(
    doc: fitz.Document,
    *,
    total_pages: int,
    ocr,
    scale: float,
    observations: dict[int, int | None],
    candidates_by_physical: dict[str, list[dict[str, Any]]],
    logger: Logger | None,
    should_stop: ShouldStop | None,
    expected_for: Callable[[int], int | None],
    max_linear_span: int,
    force_unknown_with_expected: bool = False,
    ranges: list[tuple[int, int]] | None = None,
) -> None:
    del max_linear_span
    raw_ranges = ranges or [(1, total_pages)]
    stack: list[tuple[int, int]] = []
    for left, right in raw_ranges:
        left = max(1, min(total_pages, int(left)))
        right = max(1, min(total_pages, int(right)))
        if left > right:
            left, right = right, left
        if left == right:
            _observe_page(
                doc,
                physical_page=left,
                expected_printed_page=expected_for(left),
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                force_if_unknown=force_unknown_with_expected,
            )
            continue
        stack.append((left, right))
        for physical_page in (left, right):
            _observe_page(
                doc,
                physical_page=physical_page,
                expected_printed_page=expected_for(physical_page),
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                force_if_unknown=force_unknown_with_expected,
            )

    while stack:
        if should_stop and should_stop():
            raise RuntimeError("用户请求停止")
        left, right = stack.pop()
        physical_span = right - left
        if physical_span <= 1:
            continue

        left_printed = observations.get(left)
        right_printed = observations.get(right)
        if left_printed is not None and right_printed is not None:
            printed_span = right_printed - left_printed
            if physical_span == printed_span:
                if logger:
                    logger(
                        f"[页码映射] 线性区间确认: 物理页 {left}-{right}, "
                        f"印刷页 {left_printed}-{right_printed}"
                    )
                continue

        mid = (left + right) // 2
        _observe_page(
            doc,
            physical_page=mid,
            expected_printed_page=expected_for(mid),
            total_pages=total_pages,
            ocr=ocr,
            scale=scale,
            observations=observations,
            candidates_by_physical=candidates_by_physical,
            logger=logger,
            force_if_unknown=force_unknown_with_expected,
        )
        stack.append((mid, right))
        stack.append((left, mid))


def _infer_body_start_from_observations(
    observations: dict[int, int | None],
    *,
    toc_start_physical_page: int,
    total_pages: int,
) -> int:
    votes: dict[int, int] = {}
    for physical, printed in observations.items():
        if printed is None or not (1 <= printed <= total_pages):
            continue
        inferred = physical - printed + 1
        if toc_start_physical_page <= inferred <= total_pages:
            weight = 4 if printed <= 10 else (2 if printed <= 50 else 1)
            votes[inferred] = votes.get(inferred, 0) + weight

    if not votes:
        raise RuntimeError("Paddle OCR未能从全局物理页观测中推断正文首页")
    best_offset, best_weight = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))
    if best_weight < 2:
        raise RuntimeError("Paddle OCR页码观测过少，无法可靠推断正文首页")
    return best_offset


def _filter_consistent_observations(
    observations: dict[int, int | None],
    *,
    body_start_physical_page: int,
    default_offset: int,
    max_printed_page: int,
    total_pages: int,
    logger: Logger | None,
    pin_body_start: bool = True,
) -> dict[int, int | None]:
    del total_pages
    filtered: dict[int, int | None] = {}
    for physical, printed in observations.items():
        if printed is None:
            filtered[physical] = None
            continue
        if physical < body_start_physical_page:
            filtered[physical] = None
            continue
        if not (1 <= printed <= max_printed_page):
            filtered[physical] = None
            continue
        offset_delta = abs((physical - printed) - default_offset)
        if offset_delta > MAX_EXPECTED_PAGE_DELTA:
            if logger:
                logger(
                    f"[页码映射] 丢弃不一致观测: 物理页 {physical} -> 印刷页 {printed}, "
                    f"offset_delta={offset_delta} > {MAX_EXPECTED_PAGE_DELTA}"
                )
            filtered[physical] = None
            continue
        filtered[physical] = printed
    if pin_body_start and body_start_physical_page not in filtered:
        filtered[body_start_physical_page] = 1
    return filtered


def _repair_front_pages_by_first_stable_triple(
    pages: dict[str, int | None],
    *,
    right_printed_page: int,
    total_pages: int,
    logger: Logger | None,
) -> dict[str, Any]:
    for printed in range(1, max(1, right_printed_page - 1)):
        p1 = pages.get(str(printed))
        p2 = pages.get(str(printed + 1))
        p3 = pages.get(str(printed + 2))
        if p1 is None or p2 is None or p3 is None:
            continue
        if p2 - p1 != 1 or p3 - p2 != 1:
            continue
        offset = p1 - printed
        if p2 - (printed + 1) != offset or p3 - (printed + 2) != offset:
            continue

        changed: list[dict[str, int | None]] = []
        for front_printed in range(1, printed):
            repaired_physical = front_printed + offset
            if not (1 <= repaired_physical <= total_pages):
                continue
            key = str(front_printed)
            old_physical = pages.get(key)
            if old_physical == repaired_physical:
                continue
            pages[key] = repaired_physical
            changed.append({
                "printed_page": front_printed,
                "old_physical_page": old_physical,
                "new_physical_page": repaired_physical,
            })

        repair = {
            "enabled": True,
            "stable_start_printed_page": printed,
            "stable_start_physical_page": p1,
            "offset": offset,
            "changed_count": len(changed),
            "changed": changed,
        }
        if logger:
            logger(
                f"[页码映射] 前段修整: 首个连续三页从印刷页 {printed} 开始, "
                f"offset={offset}, 修整前置页数={len(changed)}"
            )
        return repair

    if logger:
        logger("[页码映射] 前段修整: 未找到连续三页稳定映射，跳过")
    return {"enabled": False, "reason": "no_stable_triple"}


def build_page_map(
    *,
    pdf_path: Path,
    total_pages: int,
    toc_start_physical_page: int,
    ocr,
    scale: float,
    out_dir: Path,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    max_linear_span: int = 24,
    anchor_physical_page: int | None = None,
    anchor_printed_page: int | None = None,
) -> tuple[Path, int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    page_map_path = out_dir / "page_map.json"
    report_path = out_dir / "page_map_report.md"
    observations: dict[int, int | None] = {}
    candidates_by_physical: dict[str, list[dict[str, Any]]] = {}
    ocr_info = getattr(ocr, "_codex_ocr_info", {})
    if logger:
        logger(
            "[OCR] page_map model="
            f"{ocr_info.get('ocr_version', 'unknown')}, "
            f"device={ocr_info.get('device', 'unknown')}, "
            f"lang={ocr_info.get('lang', 'unknown')}, crop_regions={len(PAGE_NO_CROP_REGIONS)}"
        )

    doc = fitz.open(pdf_path)
    try:
        expected_offset: int | None = None
        pin_body_start = True
        if anchor_physical_page is not None and anchor_printed_page is not None:
            anchor_physical_page = max(1, min(total_pages, int(anchor_physical_page)))
            anchor_printed_page = max(1, int(anchor_printed_page))
            expected_offset = anchor_physical_page - anchor_printed_page
            inferred_body_start = expected_offset + 1
            continued_volume = (anchor_printed_page - anchor_physical_page) > 150
            body_start_physical_page = toc_start_physical_page if continued_volume else inferred_body_start
            if not continued_volume and not (toc_start_physical_page <= body_start_physical_page <= total_pages):
                raise RuntimeError(
                    f"中间锚点推断正文首页超出合理范围: physical={anchor_physical_page}, "
                    f"printed={anchor_printed_page}, body_start={body_start_physical_page}"
                )
            # Observe the anchor page via OCR first so bisect_ranges uses the OCR-verified offset
            _observe_page(
                doc,
                physical_page=anchor_physical_page,
                expected_printed_page=anchor_printed_page,
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
            )
            if observations.get(anchor_physical_page) is None:
                observations[anchor_physical_page] = anchor_printed_page
            else:
                ocr_anchor_printed = int(observations[anchor_physical_page])
                if abs(ocr_anchor_printed - anchor_printed_page) <= 10 and ocr_anchor_printed != anchor_printed_page:
                    if logger:
                        logger(
                            f"[页码映射] OCR修正中间锚点: 物理页 {anchor_physical_page} "
                            f"VLM={anchor_printed_page} -> OCR={ocr_anchor_printed}"
                        )
                    anchor_printed_page = ocr_anchor_printed
                    expected_offset = anchor_physical_page - anchor_printed_page
                    if not continued_volume:
                        body_start_physical_page = max(toc_start_physical_page, expected_offset + 1)
            if continued_volume:
                bisect_ranges = [(toc_start_physical_page, total_pages)]
                pin_body_start = False
            else:
                left_start = max(1, expected_offset - 5)
                right_margin = min(5, max(1, anchor_printed_page // 10))
                right_end = min(total_pages, anchor_physical_page + anchor_printed_page - right_margin)
                bisect_ranges = [(left_start, anchor_physical_page), (anchor_physical_page, right_end)]
            if logger:
                logger(
                    f"[页码映射] 使用中间锚点: 物理页 {anchor_physical_page} -> 印刷页 {anchor_printed_page}, "
                    f"初始正文首页={body_start_physical_page}, 二分区间={bisect_ranges}"
                )
        else:
            bisect_ranges = [(1, total_pages)]
            if logger:
                logger("[页码映射] 第一轮：基于全部物理页做二分OCR观测")
            _binary_observe_physical_pages(
                doc,
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                should_stop=should_stop,
                expected_for=lambda _physical: None,
                max_linear_span=max_linear_span,
                ranges=bisect_ranges,
            )
            body_start_physical_page = _infer_body_start_from_observations(
                observations,
                toc_start_physical_page=toc_start_physical_page,
                total_pages=total_pages,
            )
            observations[body_start_physical_page] = 1

        if logger:
            logger(f"[页码映射] 推断正文首页: 物理页 {body_start_physical_page}")
            logger(f"[页码映射] 第二轮：带期望页码二分细化区间 {bisect_ranges}")
        _binary_observe_physical_pages(
            doc,
            total_pages=total_pages,
            ocr=ocr,
            scale=scale,
            observations=observations,
            candidates_by_physical=candidates_by_physical,
            logger=logger,
            should_stop=should_stop,
            expected_for=lambda physical: (
                max(1, physical - expected_offset) if expected_offset is not None and physical > expected_offset else (
                    physical - body_start_physical_page + 1 if physical >= body_start_physical_page else None
                )
            ),
            max_linear_span=max_linear_span,
            force_unknown_with_expected=True,
            ranges=bisect_ranges,
        )
    finally:
        doc.close()

    initial_offset = expected_offset if expected_offset is not None else body_start_physical_page - 1
    ocr_observed_page_count = len(candidates_by_physical)
    if logger:
        logger(f"[页码映射] PaddleOCR实际识别物理页数: {ocr_observed_page_count}")
    max_printed_page = max(total_pages, total_pages - initial_offset)

    # Filter with wider tolerance around initial_offset, without overwriting real OCR observation on body_start
    observations = _filter_consistent_observations(
        observations,
        body_start_physical_page=max(1, body_start_physical_page - 5),
        default_offset=initial_offset,
        max_printed_page=max_printed_page,
        total_pages=total_pages,
        logger=logger,
        pin_body_start=pin_body_start and (expected_offset is None),
    )
    valid_body_points = [
        (physical, printed)
        for physical, printed in observations.items()
        if printed is not None and printed >= 1
    ]
    if not valid_body_points:
        raise RuntimeError("Paddle OCR未能建立正文页码观测点")
    right_physical_page, right_printed_page = max(valid_body_points, key=lambda item: item[0])
    printed_candidates, segments = _fill_linear_candidates(observations, right_printed_page)
    pages: dict[str, int | None] = {}
    duplicates: dict[str, list[int]] = {}

    default_offset = _dominant_segment_offset(segments, initial_offset)

    for printed in range(1, right_printed_page + 1):
        cands = sorted(set(printed_candidates.get(printed, [])))
        if not cands:
            pages[str(printed)] = None
        else:
            # If multiple candidates exist, pick the one closest to printed + default_offset
            cands.sort(key=lambda phys: (abs((phys - printed) - default_offset), phys))
            pages[str(printed)] = cands[0]
            if len(cands) > 1:
                duplicates[str(printed)] = sorted(cands)

    front_repair = _repair_front_pages_by_first_stable_triple(
        pages,
        right_printed_page=right_printed_page,
        total_pages=total_pages,
        logger=logger,
    )
    if front_repair.get("enabled") and isinstance(front_repair.get("offset"), int):
        front_offset = int(front_repair["offset"])
        body_start_physical_page = max(1, front_offset + 1)
    else:
        body_start_physical_page = max(1, default_offset + 1)

    raw_missing_before_interp = [
        printed for printed in range(1, right_printed_page + 1) if pages.get(str(printed)) is None
    ]
    interpolated_count = _interpolate_missing_pages(
        pages,
        right_printed_page=right_printed_page,
        total_pages=total_pages,
        default_offset=default_offset,
    )
    if logger and interpolated_count:
        logger(f"[页码映射] 邻近二分锚点插值补齐无页码/插图页: {interpolated_count} 页")
    missing = [printed for printed in range(1, right_printed_page + 1) if pages.get(str(printed)) is None]

    data = {
        "version": 5,
        "mode": "llm_mid_anchor_paddle_bisect_ranges"
        if anchor_physical_page is not None and anchor_printed_page is not None
        else "paddle_bisect_all_physical",
        "anchor_physical_page": anchor_physical_page,
        "anchor_printed_page": anchor_printed_page,
        "bisect_ranges": bisect_ranges,
        "body_start_physical_page": body_start_physical_page,
        "right_anchor_physical_page": right_physical_page,
        "right_anchor_printed_page": right_printed_page,
        "default_offset": default_offset,
        "max_printed_page": max_printed_page,
        "max_linear_span": max_linear_span,
        "ocr_observed_page_count": ocr_observed_page_count,
        "front_repair": front_repair,
        "interpolated_count": interpolated_count,
        "unobserved_before_interpolation": raw_missing_before_interp,
        "ocr": ocr_info,
        "pages": pages,
        "missing": missing,
    }
    page_map_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    write_page_map_report(
        report_path,
        data,
        observations=observations,
        candidates_by_physical=candidates_by_physical,
        duplicates=duplicates,
        segments=segments,
    )
    return page_map_path, body_start_physical_page, default_offset


def write_page_map_report(
    path: Path,
    data: dict,
    *,
    observations: dict[int, int | None],
    candidates_by_physical: dict[str, list[dict[str, Any]]],
    duplicates: dict[str, list[int]],
    segments: list[dict[str, int]],
) -> None:
    ocr_info = data.get("ocr") or {}
    mode_names = {
        "llm_mid_anchor_paddle_bisect_ranges": "大模型中间页锚点 + PaddleOCR二分区间",
        "paddle_bisect_all_physical": "PaddleOCR全物理页二分观测",
    }
    region_names = {
        "bottom_center": "底部中央",
        "bottom_left": "左下",
        "bottom_right": "右下",
        "top_center": "顶部中央",
        "top_left": "左上",
        "top_right": "右上",
    }
    front_repair = data.get("front_repair") or {}
    if front_repair.get("enabled"):
        front_repair_text = (
            f"已启用，稳定起始印刷页={front_repair.get('stable_start_printed_page')}，"
            f"稳定起始物理页={front_repair.get('stable_start_physical_page')}，"
            f"偏移量={front_repair.get('offset')}，修整数量={front_repair.get('changed_count')}"
        )
    else:
        front_repair_text = f"未启用，原因={front_repair.get('reason', '无')}"
    lines = [
        "# 页码映射报告",
        "",
        f"- 建立方式: {mode_names.get(str(data.get('mode')), data.get('mode'))}",
        f"- 主体偏移量: {data.get('default_offset')}",
        f"- 正文起始物理页: {data.get('body_start_physical_page')}",
        f"- 右侧锚点: 物理页={data.get('right_anchor_physical_page')}，印刷页={data.get('right_anchor_printed_page')}",
        f"- OCR版本: {ocr_info.get('ocr_version')}",
        f"- 运行设备: {ocr_info.get('device')}",
        f"- 识别语言: {ocr_info.get('lang')}",
        f"- 裁剪区域: {', '.join(region_names.get(name, name) for name, _region, _weight in PAGE_NO_CROP_REGIONS)}",
        f"- OCR实际观测页数: {data.get('ocr_observed_page_count')}",
        f"- 前段修整: {front_repair_text}",
        f"- 线性区间数: {len(segments)}",
        f"- 邻近锚点插值补齐页数: {data.get('interpolated_count', 0)}",
        f"- 最终未映射印刷页数: {len(data.get('missing') or [])}",
        f"- 重复候选印刷页数: {len(duplicates)}",
        "",
        "## 最终未映射的印刷页",
    ]
    missing = data.get("missing") or []
    lines.extend([f"- {x}" for x in missing] if missing else ["- 无"])

    lines.extend(["", "## 重复候选页"])
    if duplicates:
        lines.extend([f"- 印刷页 {k}: 物理页 {', '.join(str(x) for x in v)}" for k, v in duplicates.items()])
    else:
        lines.append("- 无")

    lines.extend(["", "## 线性映射区间"])
    if segments:
        for item in segments:
            lines.append(
                f"- 印刷页 {item['from_printed']}-{item['to_printed']}: "
                f"物理页 {item['from_physical']}-{item['to_physical']}，偏移量={item['offset']}"
            )
    else:
        lines.append("- 无")

    lines.extend(["", "## OCR观测记录"])
    for physical_page in sorted(observations):
        printed_page = observations[physical_page]
        candidates = candidates_by_physical.get(str(physical_page)) or []
        candidate_text = "; ".join(
            f"印刷页={c.get('printed_page')}@区域={region_names.get(str(c.get('region')), c.get('region'))} "
            f"得分={c.get('score')} 文本={c.get('text')!r}"
            for c in candidates[:5]
        )
        lines.append(f"- 物理页 {physical_page}: 印刷页 {printed_page}；候选: {candidate_text or '无'}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_page_map(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_printed_page(page_map: dict, printed_page: int) -> int | None:
    pages = page_map.get("pages") or {}
    value = pages.get(str(printed_page))
    return int(value) if isinstance(value, int) else None
