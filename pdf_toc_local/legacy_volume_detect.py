from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import fitz
import numpy as np

from toc_scan import MIN_TOC_EDGE_PAGE_NOS, is_toc_start_signal


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]

PAGE_NO_TOKEN_RE = re.compile(r"(?<!\d)(\d{1,5})(?!\d)")
STRICT_PAGE_NO_RE = re.compile(r"^\s*(?:p\.?|page)?\s*[-.:]?\s*(\d{1,5})\s*[-.]?\s*$", re.I)

HORIZONTAL_CROP_REGIONS = [
    ("bottom_center", (0.25, 0.82, 0.75, 1.00), 4.0),
    ("bottom_left", (0.00, 0.80, 0.38, 1.00), 3.2),
    ("bottom_right", (0.62, 0.80, 1.00, 1.00), 3.2),
    ("top_center", (0.25, 0.00, 0.75, 0.18), 2.8),
    ("top_left", (0.00, 0.00, 0.40, 0.20), 2.4),
    ("top_right", (0.60, 0.00, 1.00, 0.20), 2.4),
    ("left_edge", (0.00, 0.18, 0.16, 0.82), 1.8),
    ("right_edge", (0.84, 0.18, 1.00, 0.82), 1.8),
]

VERTICAL_CROP_REGIONS = [
    ("right_edge", (0.78, 0.08, 1.00, 0.92), 4.2),
    ("left_edge", (0.00, 0.08, 0.22, 0.92), 4.0),
    ("top_right", (0.58, 0.00, 1.00, 0.26), 3.0),
    ("top_left", (0.00, 0.00, 0.42, 0.26), 2.8),
    ("bottom_right", (0.58, 0.74, 1.00, 1.00), 2.8),
    ("bottom_left", (0.00, 0.74, 0.42, 1.00), 2.6),
    ("top_center", (0.25, 0.00, 0.75, 0.18), 1.8),
    ("bottom_center", (0.25, 0.82, 0.75, 1.00), 1.8),
]


@dataclass
class PageSample:
    physical_page: int
    printed_page: int | None
    offset: int | None
    score: float
    source: str
    text: str = ""


@dataclass
class VolumeRange:
    id: int
    title: str
    physical_start: int
    physical_end: int
    body_start_hint: int | None
    offset_hint: int | None
    confidence: float
    reason: str


def _crop_regions(layout: str) -> list[tuple[str, tuple[float, float, float, float], float]]:
    return VERTICAL_CROP_REGIONS if layout == "vertical" else HORIZONTAL_CROP_REGIONS


def _pixmap_to_array(pix: fitz.Pixmap) -> np.ndarray:
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        arr = np.repeat(arr, 3, axis=2)
    return arr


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
        texts = first.get("rec_texts")
        scores = first.get("rec_scores")
        boxes = first.get("rec_boxes")
        if boxes is None:
            boxes = first.get("rec_polys")
        if texts is None:
            texts = []
        if scores is None:
            scores = []
        if boxes is None:
            boxes = []
        for i, text in enumerate(texts):
            entries.append({
                "text": str(text).strip(),
                "score": float(scores[i]) if i < len(scores) else 1.0,
                "box": boxes[i] if i < len(boxes) else None,
            })
        return entries

    blocks = first if isinstance(first, list) else result
    for item in blocks:
        if item is None or len(item) < 2 or item[1] is None:
            continue
        entries.append({
            "text": str(item[1][0]).strip(),
            "score": float(item[1][1]) if len(item[1]) > 1 else 1.0,
            "box": item[0],
        })
    return entries


def recognize_printed_page(page: fitz.Page, *, ocr, scale: float, layout: str) -> PageSample:
    candidates: list[dict[str, Any]] = []
    rect = page.rect
    crop_scale = max(3.0, scale * 2.4)

    for region_name, region, region_weight in _crop_regions(layout):
        x0, y0, x1, y1 = region
        clip = fitz.Rect(
            rect.x0 + rect.width * x0,
            rect.y0 + rect.height * y0,
            rect.x0 + rect.width * x1,
            rect.y0 + rect.height * y1,
        )
        pix = page.get_pixmap(matrix=fitz.Matrix(crop_scale, crop_scale), clip=clip, alpha=False)
        for entry in _ocr_array_entries(_pixmap_to_array(pix), ocr):
            text = str(entry.get("text") or "").strip()
            if not text:
                continue
            strict = STRICT_PAGE_NO_RE.match(text)
            if strict:
                tokens = [int(strict.group(1))]
                strict_bonus = 1.5
            else:
                tokens = [int(m.group(1)) for m in PAGE_NO_TOKEN_RE.finditer(text)]
                strict_bonus = 0.0
            for token in tokens:
                if not (1 <= token <= 20000):
                    continue
                text_penalty = 0.0
                if len(text) > 16:
                    text_penalty += 1.0
                if len(tokens) > 1:
                    text_penalty += 0.8
                score = region_weight + strict_bonus + min(float(entry.get("score", 1.0)), 1.0) - text_penalty
                candidates.append({
                    "printed_page": token,
                    "score": score,
                    "source": region_name,
                    "text": text,
                })

    physical_page = page.number + 1
    if not candidates:
        return PageSample(physical_page, None, None, 0.0, "unknown")
    candidates.sort(key=lambda item: item["score"], reverse=True)
    best = candidates[0]
    printed = int(best["printed_page"])
    return PageSample(
        physical_page=physical_page,
        printed_page=printed,
        offset=physical_page - printed,
        score=round(float(best["score"]), 4),
        source=str(best["source"]),
        text=str(best.get("text") or ""),
    )


def build_sample_pages(total_pages: int, *, block_size: int = 100) -> list[int]:
    pages: set[int] = set()
    for start in range(1, total_pages + 1, block_size):
        end = min(total_pages, start + block_size - 1)
        span = end - start
        for ratio in (0.2, 0.5, 0.8):
            pages.add(max(1, min(total_pages, start + int(round(span * ratio)))))
    return sorted(pages)


def _is_reset_signal(left: PageSample, right: PageSample) -> bool:
    if left.printed_page is None or right.printed_page is None:
        return False
    if left.offset is None or right.offset is None:
        return False
    if right.printed_page < left.printed_page - 30:
        return True
    if right.offset - left.offset > 50:
        return True
    return right.printed_page <= 20 and left.printed_page >= 80


def _refine_body_start(
    doc: fitz.Document,
    *,
    left: PageSample,
    right: PageSample,
    ocr,
    scale: float,
    layout: str,
    logger: Logger | None,
    should_stop: ShouldStop | None,
) -> tuple[int, int | None, float]:
    if left.offset is None or right.offset is None:
        return right.physical_page, right.offset, 0.4

    old_offset = left.offset
    new_offset = right.offset
    low = left.physical_page + 1
    high = right.physical_page
    best = right

    while low <= high:
        if should_stop and should_stop():
            raise RuntimeError("用户请求停止")
        mid = (low + high) // 2
        sample = recognize_printed_page(doc.load_page(mid - 1), ocr=ocr, scale=scale, layout=layout)
        if sample.printed_page is None or sample.offset is None:
            break
        old_distance = abs(sample.offset - old_offset)
        new_distance = abs(sample.offset - new_offset)
        if new_distance <= old_distance or sample.printed_page <= 20:
            best = sample
            high = mid - 1
        else:
            low = mid + 1

    body_start = best.physical_page - best.printed_page + 1 if best.printed_page else best.physical_page
    body_start = max(1, min(doc.page_count, body_start))
    if logger:
        logger(
            "[分册扫描] 边界精修: "
            f"old physical={left.physical_page}, printed={left.printed_page}, offset={old_offset}; "
            f"new physical={best.physical_page}, printed={best.printed_page}, offset={best.offset}; "
            f"body_start_hint={body_start}"
        )
    return body_start, best.offset, min(0.95, max(0.55, best.score / 7.0))


def detect_volume_ranges(
    *,
    pdf_path: Path,
    total_pages: int,
    ocr,
    scale: float,
    layout: str,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    block_size: int = 100,
    frontmatter_backscan: int = 40,
) -> dict[str, Any]:
    sample_pages = build_sample_pages(total_pages, block_size=block_size)
    samples: list[PageSample] = []
    cuts: list[dict[str, Any]] = []

    doc = fitz.open(pdf_path)
    try:
        for physical_page in sample_pages:
            if should_stop and should_stop():
                raise RuntimeError("用户请求停止")
            sample = recognize_printed_page(doc.load_page(physical_page - 1), ocr=ocr, scale=scale, layout=layout)
            samples.append(sample)
            if logger:
                logger(
                    "[分册扫描] 抽样 "
                    f"physical={sample.physical_page}, printed={sample.printed_page}, "
                    f"offset={sample.offset}, score={sample.score:.2f}, source={sample.source}"
                )

        reliable = [s for s in samples if s.printed_page is not None and s.offset is not None and s.score >= 3.0]
        for left, right in zip(reliable, reliable[1:]):
            if not _is_reset_signal(left, right):
                continue
            body_start, offset, confidence = _refine_body_start(
                doc,
                left=left,
                right=right,
                ocr=ocr,
                scale=scale,
                layout=layout,
                logger=logger,
                should_stop=should_stop,
            )
            volume_start = max(1, body_start - frontmatter_backscan)
            if cuts and volume_start <= cuts[-1]["volume_start"]:
                continue
            cuts.append({
                "volume_start": volume_start,
                "body_start_hint": body_start,
                "offset_hint": offset,
                "confidence": confidence,
                "reason": (
                    f"printed reset/offset jump between physical {left.physical_page} "
                    f"and {right.physical_page}"
                ),
            })
    finally:
        doc.close()

    starts = [1] + [int(cut["volume_start"]) for cut in cuts]
    volumes: list[VolumeRange] = []
    for i, start in enumerate(starts):
        end = (starts[i + 1] - 1) if i + 1 < len(starts) else total_pages
        cut = cuts[i - 1] if i > 0 else {}
        volumes.append(VolumeRange(
            id=i + 1,
            title=f"第{i + 1}册",
            physical_start=max(1, start),
            physical_end=max(start, end),
            body_start_hint=cut.get("body_start_hint"),
            offset_hint=cut.get("offset_hint"),
            confidence=float(cut.get("confidence", 1.0 if len(starts) == 1 else 0.75)),
            reason=str(cut.get("reason", "first volume")),
        ))

    if logger:
        logger(f"[分册扫描] 完成: 检测到 {len(volumes)} 册")
        for vol in volumes:
            logger(
                f"[分册扫描] {vol.title}: physical={vol.physical_start}-{vol.physical_end}, "
                f"body_hint={vol.body_start_hint}, offset_hint={vol.offset_hint}, confidence={vol.confidence:.2f}"
            )

    return {
        "version": 1,
        "block_size": block_size,
        "frontmatter_backscan": frontmatter_backscan,
        "layout": layout,
        "samples": [asdict(sample) for sample in samples],
        "cuts": cuts,
        "volumes": [asdict(volume) for volume in volumes],
    }


def save_volume_detection(out_dir: Path, result: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "volume_ranges.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Volume Detection",
        "",
        f"- version: {result.get('version')}",
        f"- layout: {result.get('layout')}",
        f"- block_size: {result.get('block_size')}",
        f"- volume_count: {len(result.get('volumes') or [])}",
        "",
        "## Volumes",
    ]
    for vol in result.get("volumes") or []:
        lines.append(
            f"- {vol.get('title')}: physical {vol.get('physical_start')}-{vol.get('physical_end')}, "
            f"body_hint={vol.get('body_start_hint')}, offset_hint={vol.get('offset_hint')}, "
            f"confidence={vol.get('confidence')}, reason={vol.get('reason')}"
        )
    lines.extend(["", "## Samples"])
    for sample in result.get("samples") or []:
        lines.append(
            f"- physical {sample.get('physical_page')}: printed={sample.get('printed_page')}, "
            f"offset={sample.get('offset')}, score={sample.get('score')}, source={sample.get('source')}, "
            f"text={sample.get('text')!r}"
        )
    (out_dir / "volume_ranges.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def scan_full_page_numbers(
    *,
    pdf_path: Path,
    total_pages: int,
    ocr,
    scale: float,
    layout: str,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
) -> list[dict[str, Any]]:
    observations: dict[int, PageSample] = {}
    linear_segments: list[tuple[int, int]] = []

    def observe(doc: fitz.Document, physical_page: int) -> None:
        if physical_page in observations:
            return
        sample = recognize_printed_page(doc.load_page(physical_page - 1), ocr=ocr, scale=scale, layout=layout)
        observations[physical_page] = sample
        if logger:
            logger(
                "[二分页码观察] "
                f"physical={sample.physical_page}/{total_pages}, printed={sample.printed_page}, "
                f"offset={sample.offset}, score={sample.score:.2f}, source={sample.source}"
            )

    def is_linear_interval(left: int, right: int) -> bool:
        left_sample = observations.get(left)
        right_sample = observations.get(right)
        return (
            left_sample is not None
            and right_sample is not None
            and left_sample.printed_page is not None
            and right_sample.printed_page is not None
            and right - left == right_sample.printed_page - left_sample.printed_page
        )

    def bisect_linear(doc: fitz.Document, left: int, right: int, depth: int = 0) -> None:
        if should_stop and should_stop():
            raise RuntimeError("用户请求停止")
        observe(doc, left)
        observe(doc, right)

        if right <= left:
            return
        if is_linear_interval(left, right):
            linear_segments.append((left, right))
            if logger:
                left_sample = observations[left]
                right_sample = observations[right]
                logger(
                    "[二分页码观察] 线性区间确认: "
                    f"depth={depth}, physical={left}-{right}, "
                    f"printed={left_sample.printed_page}-{right_sample.printed_page}"
                )
            return
        if right - left <= 1:
            return

        mid = (left + right) // 2
        observe(doc, mid)
        bisect_linear(doc, left, mid, depth + 1)
        bisect_linear(doc, mid, right, depth + 1)

    doc = fitz.open(pdf_path)
    try:
        bisect_linear(doc, 1, total_pages)
    finally:
        doc.close()

    physical_to_sample: dict[int, PageSample] = {
        physical: PageSample(physical, None, None, 0.0, "unknown")
        for physical in range(1, total_pages + 1)
    }
    for left, right in linear_segments:
        left_sample = observations[left]
        right_sample = observations[right]
        if left_sample.printed_page is None or right_sample.printed_page is None:
            continue
        physical_span = right - left
        printed_span = right_sample.printed_page - left_sample.printed_page
        if physical_span <= 0 or physical_span != printed_span:
            continue
        fill_score = min(left_sample.score, right_sample.score)
        for step in range(physical_span + 1):
            physical = left + step
            printed = left_sample.printed_page + step
            physical_to_sample[physical] = PageSample(
                physical_page=physical,
                printed_page=printed,
                offset=physical - printed,
                score=fill_score,
                source="linear_fill",
            )

    for physical, observed in observations.items():
        physical_to_sample[physical] = observed

    samples = [asdict(physical_to_sample[physical]) for physical in range(1, total_pages + 1)]
    if logger:
        linear_filled = sum(1 for item in samples if item.get("source") == "linear_fill")
        unknown = sum(1 for item in samples if item.get("printed_page") is None)
        logger(
            "[二分页码观察] 完成: "
            f"OCR观察页={len(observations)}, 线性补全页={linear_filled}, 空值页={unknown}, 总页={total_pages}"
        )
    return samples


def _median_int(values: list[int]) -> int:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid]


def _body_segments_from_samples(
    samples: list[dict[str, Any]],
    *,
    min_run: int = 3,
    offset_tolerance: int = 5,
    offset_jump: int = 30,
) -> list[dict[str, Any]]:
    reliable = [
        s for s in samples
        if isinstance(s.get("printed_page"), int)
        and isinstance(s.get("offset"), int)
        and float(s.get("score") or 0.0) >= 3.0
    ]
    segments: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal cur
        if len(cur) < min_run:
            cur = []
            return
        offsets = [int(s["offset"]) for s in cur]
        printed_values = [int(s["printed_page"]) for s in cur]
        offset = _median_int(offsets)
        start = int(cur[0]["physical_page"])
        end = int(cur[-1]["physical_page"])
        body_start = start - (int(cur[0]["printed_page"]) - 1)
        segments.append({
            "physical_start": max(1, body_start),
            "physical_end_observed": end,
            "first_observed_physical": start,
            "last_observed_physical": end,
            "offset": offset,
            "first_printed": printed_values[0],
            "last_printed": printed_values[-1],
            "sample_count": len(cur),
        })
        cur = []

    for sample in reliable:
        if not cur:
            cur.append(sample)
            continue
        prev = cur[-1]
        offset_delta = abs(int(sample["offset"]) - _median_int([int(s["offset"]) for s in cur[-5:]]))
        printed_reset = int(sample["printed_page"]) < int(prev["printed_page"]) - offset_jump
        physical_gap = int(sample["physical_page"]) - int(prev["physical_page"])
        if offset_delta > offset_tolerance or printed_reset or physical_gap > 20:
            flush()
        cur.append(sample)
    flush()

    merged: list[dict[str, Any]] = []
    for seg in segments:
        if not merged:
            merged.append(seg)
            continue
        prev = merged[-1]
        if abs(int(prev["offset"]) - int(seg["offset"])) <= offset_tolerance and int(seg["physical_start"]) <= int(prev["physical_end_observed"]) + 20:
            prev["physical_end_observed"] = seg["physical_end_observed"]
            prev["last_observed_physical"] = seg["last_observed_physical"]
            prev["last_printed"] = seg["last_printed"]
            prev["sample_count"] = int(prev["sample_count"]) + int(seg["sample_count"])
        else:
            merged.append(seg)
    return merged


def _null_blocks(samples: list[dict[str, Any]], total_pages: int, *, expand_right: int = 10) -> list[tuple[int, int, str]]:
    blocks: list[tuple[int, int, str]] = []
    start: int | None = None
    prev: int | None = None
    for sample in samples:
        physical = int(sample["physical_page"])
        is_null = sample.get("printed_page") is None
        if is_null and start is None:
            start = physical
        if not is_null and start is not None:
            end = prev if prev is not None else physical - 1
            blocks.append((start, min(total_pages, end + expand_right), "null_block"))
            start = None
        prev = physical
    if start is not None:
        blocks.append((start, total_pages, "null_block"))
    return blocks


def _candidate_ranges(
    samples: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    total_pages: int,
) -> list[tuple[int, int, str]]:
    ranges = _null_blocks(samples, total_pages)
    ordered_segments = sorted(segments, key=lambda item: int(item["physical_start"]))
    for idx, seg in enumerate(ordered_segments):
        body_start = int(seg["physical_start"])
        prev_end = int(ordered_segments[idx - 1]["physical_end_observed"]) if idx > 0 else 0
        ranges.append((max(prev_end + 1, body_start - 80, 1), max(1, body_start - 1), "before_body_segment"))

    normalized: list[tuple[int, int, str]] = []
    for start, end, reason in ranges:
        start = max(1, min(total_pages, int(start)))
        end = max(start, min(total_pages, int(end)))
        if end - start + 1 >= 2:
            normalized.append((start, end, reason))
    normalized.sort(key=lambda item: (item[0], item[1]))

    merged: list[tuple[int, int, str]] = []
    for start, end, reason in normalized:
        if not merged or start > merged[-1][1] + 3:
            merged.append((start, end, reason))
        else:
            old_start, old_end, old_reason = merged[-1]
            merged[-1] = (old_start, max(old_end, end), f"{old_reason}+{reason}")
    return merged


def _toc_blocks_from_candidates(
    *,
    pdf_path: Path,
    candidates: list[tuple[int, int, str]],
    ocr,
    scale: float,
    layout: str,
    logger: Logger | None,
    should_stop: ShouldStop | None,
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    doc = fitz.open(pdf_path)
    try:
        for start, end, reason in candidates:
            toc_start: int | None = None
            stats: list[dict[str, Any]] = []
            for physical_page in range(start, end + 1):
                if should_stop and should_stop():
                    raise RuntimeError("用户请求停止")
                page = doc.load_page(physical_page - 1)
                hit, hit_reason, keyword_block, page_no_count, edge_counts = is_toc_start_signal(
                    page,
                    ocr=ocr,
                    scale=scale,
                    layout=layout,
                )
                stat = {
                    "physical_page": physical_page,
                    "keyword_hit": bool(keyword_block),
                    "page_no_count": page_no_count,
                    "edge_counts": edge_counts,
                    "hit_reason": hit_reason,
                }
                stats.append(stat)
                if logger:
                    logger(
                        "[目录块筛查] "
                        f"candidate={start}-{end}, page={physical_page}, "
                        f"keyword={stat['keyword_hit']}, edge_page_no_count={page_no_count}, "
                        f"edge_counts={edge_counts}"
                    )
                if toc_start is None and hit:
                    toc_start = physical_page

            if toc_start is None:
                continue

            eligible = [
                int(s["physical_page"]) for s in stats
                if int(s["physical_page"]) >= toc_start
                and (int(s["page_no_count"]) >= MIN_TOC_EDGE_PAGE_NOS or bool(s["keyword_hit"]))
            ]
            if not eligible:
                continue
            toc_end = min(end, max(eligible) + 1)
            blocks.append({
                "toc_start": toc_start,
                "toc_end": toc_end,
                "candidate_start": start,
                "candidate_end": end,
                "reason": reason,
                "stats": [s for s in stats if toc_start <= int(s["physical_page"]) <= toc_end],
            })
            if logger:
                logger(f"[目录块筛查] 命中目录块: toc={toc_start}-{toc_end}, candidate={start}-{end}, reason={reason}")
    finally:
        doc.close()

    deduped: list[dict[str, Any]] = []
    for block in sorted(blocks, key=lambda item: (int(item["toc_start"]), int(item["toc_end"]))):
        if deduped and int(block["toc_start"]) <= int(deduped[-1]["toc_end"]):
            if int(block["toc_end"]) > int(deduped[-1]["toc_end"]):
                deduped[-1]["toc_end"] = block["toc_end"]
            continue
        deduped.append(block)
    return deduped


def _pages_for_volume(samples: list[dict[str, Any]], start: int, end: int) -> dict[str, int]:
    pages: dict[str, int] = {}
    for sample in samples:
        physical = int(sample["physical_page"])
        printed = sample.get("printed_page")
        if not (start <= physical <= end) or not isinstance(printed, int):
            continue
        key = str(printed)
        if key not in pages:
            pages[key] = physical
    return pages


def _linear_ranges_from_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranges: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    last_physical: int | None = None
    last_printed: int | None = None
    last_offset: int | None = None

    def close_current() -> None:
        nonlocal current
        if current is not None:
            ranges.append(current)
            current = None

    for sample in sorted(samples, key=lambda item: int(item["physical_page"])):
        physical = int(sample["physical_page"])
        printed = sample.get("printed_page")
        offset = sample.get("offset")
        if not isinstance(printed, int) or not isinstance(offset, int):
            close_current()
            last_physical = None
            last_printed = None
            last_offset = None
            continue

        continues = (
            current is not None
            and last_physical is not None
            and last_printed is not None
            and last_offset is not None
            and physical == last_physical + 1
            and printed == last_printed + 1
            and offset == last_offset
        )
        if not continues:
            close_current()
            current = {
                "physical_start": physical,
                "physical_end": physical,
                "printed_start": printed,
                "printed_end": printed,
                "offset": offset,
            }
        else:
            current["physical_end"] = physical
            current["printed_end"] = printed

        last_physical = physical
        last_printed = printed
        last_offset = offset

    close_current()
    return ranges


def _null_ranges_from_samples(samples: list[dict[str, Any]]) -> list[dict[str, int]]:
    ranges: list[dict[str, int]] = []
    start: int | None = None
    prev: int | None = None
    for sample in sorted(samples, key=lambda item: int(item["physical_page"])):
        physical = int(sample["physical_page"])
        if sample.get("printed_page") is None:
            if start is None:
                start = physical
        elif start is not None:
            ranges.append({"start": start, "end": prev if prev is not None else physical - 1})
            start = None
        prev = physical
    if start is not None and prev is not None:
        ranges.append({"start": start, "end": prev})
    return ranges


def detect_volumes_from_full_page_map(
    *,
    pdf_path: Path,
    total_pages: int,
    ocr_page,
    ocr_text,
    scale: float,
    layout: str,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
) -> dict[str, Any]:
    samples = scan_full_page_numbers(
        pdf_path=pdf_path,
        total_pages=total_pages,
        ocr=ocr_page,
        scale=scale,
        layout=layout,
        logger=logger,
        should_stop=should_stop,
    )
    segments = _body_segments_from_samples(samples)
    candidates = _candidate_ranges(samples, segments, total_pages)
    toc_blocks = _toc_blocks_from_candidates(
        pdf_path=pdf_path,
        candidates=candidates,
        ocr=ocr_text,
        scale=scale,
        layout=layout,
        logger=logger,
        should_stop=should_stop,
    )

    volumes: list[dict[str, Any]] = []
    for idx, block in enumerate(toc_blocks, 1):
        toc_end = int(block["toc_end"])
        next_toc_start = int(toc_blocks[idx]["toc_start"]) if idx < len(toc_blocks) else total_pages + 1
        body_candidates = [
            seg for seg in segments
            if int(seg["physical_start"]) > toc_end and int(seg["physical_start"]) < next_toc_start
        ]
        if not body_candidates:
            body_candidates = [
                seg for seg in segments
                if int(seg["first_observed_physical"]) > toc_end and int(seg["first_observed_physical"]) < next_toc_start
            ]
        if not body_candidates:
            if logger:
                logger(f"[分册构造] 丢弃目录块 {block['toc_start']}-{block['toc_end']}：后方未找到正文页码段")
            continue
        body = body_candidates[0]
        physical_start = int(block["candidate_start"])
        physical_end = next_toc_start - 1 if next_toc_start <= total_pages else total_pages
        page_offset = int(body["offset"])
        volume = {
            "id": len(volumes) + 1,
            "title": f"第{len(volumes) + 1}册",
            "physical_start": physical_start,
            "physical_end": physical_end,
            "toc_start_physical_page": int(block["toc_start"]),
            "toc_end_physical_page": int(block["toc_end"]),
            "body_start_physical_page": int(body["physical_start"]),
            "page_offset": page_offset,
            "pages": _pages_for_volume(samples, int(body["physical_start"]), physical_end),
            "source": "full_page_number_map",
            "candidate_reason": block["reason"],
        }
        volumes.append(volume)
        if logger:
            logger(
                f"[分册构造] {volume['title']}: physical={physical_start}-{physical_end}, "
                f"toc={volume['toc_start_physical_page']}-{volume['toc_end_physical_page']}, "
                f"body={volume['body_start_physical_page']}, offset={page_offset}, "
                f"mapped_pages={len(volume['pages'])}"
            )

    return {
        "version": 2,
        "mode": "full_page_number_map",
        "layout": layout,
        "samples": samples,
        "body_segments": segments,
        "linear_ranges": _linear_ranges_from_samples(samples),
        "null_ranges": _null_ranges_from_samples(samples),
        "candidate_ranges": [
            {"start": start, "end": end, "reason": reason} for start, end, reason in candidates
        ],
        "toc_blocks": toc_blocks,
        "volumes": volumes,
    }


def save_full_page_volume_detection(out_dir: Path, result: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "full_page_number_map.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# 全书页码识别报告",
        "",
        f"- 模式: {result.get('mode')}",
        f"- 排版方向: {result.get('layout')}",
        f"- 总页码记录数: {len(result.get('samples') or [])}",
        f"- 确定线性页码段: {len(result.get('linear_ranges') or [])}",
        f"- 空值区间: {len(result.get('null_ranges') or [])}",
        f"- 目录块: {len(result.get('toc_blocks') or [])}",
        f"- 分册: {len(result.get('volumes') or [])}",
        "",
        "## 分册结果",
    ]
    for vol in result.get("volumes") or []:
        lines.append(
            f"- {vol.get('title')}: 物理页 {vol.get('physical_start')}-{vol.get('physical_end')}；"
            f"目录页 {vol.get('toc_start_physical_page')}-{vol.get('toc_end_physical_page')}；"
            f"正文首页 {vol.get('body_start_physical_page')}；"
            f"页码偏移 {vol.get('page_offset')}；"
            f"分册内页码映射 {len(vol.get('pages') or {})} 页"
        )

    lines.extend(["", "## 确定线性页码段"])
    linear_ranges = result.get("linear_ranges") or []
    if linear_ranges:
        for item in linear_ranges:
            lines.append(
                f"- 物理页 {item.get('physical_start')}-{item.get('physical_end')} "
                f"=> 印刷页 {item.get('printed_start')}-{item.get('printed_end')} "
                f"（偏移 {item.get('offset')}）"
            )
    else:
        lines.append("- 无")

    lines.extend(["", "## 空值区间"])
    null_ranges = result.get("null_ranges") or []
    if null_ranges:
        for item in null_ranges:
            lines.append(f"- 物理页 {item.get('start')}-{item.get('end')} => 印刷页 空值")
    else:
        lines.append("- 无")

    lines.extend(["", "## 正文段候选（调试）"])
    for seg in result.get("body_segments") or []:
        lines.append(
            f"- 物理页 {seg.get('physical_start')}-{seg.get('physical_end_observed')}；"
            f"实际观察 {seg.get('first_observed_physical')}-{seg.get('last_observed_physical')}；"
            f"印刷页 {seg.get('first_printed')}-{seg.get('last_printed')}；"
            f"偏移 {seg.get('offset')}；样本 {seg.get('sample_count')}"
        )

    lines.extend(["", "## 目录候选区间"])
    for item in result.get("candidate_ranges") or []:
        lines.append(f"- 物理页 {item.get('start')}-{item.get('end')}；原因: {item.get('reason')}")

    lines.extend(["", "## 确定目录块"])
    for block in result.get("toc_blocks") or []:
        lines.append(
            f"- 目录页 {block.get('toc_start')}-{block.get('toc_end')}；"
            f"来自候选区间 {block.get('candidate_start')}-{block.get('candidate_end')}；"
            f"原因: {block.get('reason')}"
        )

    lines.extend(["", "## 物理页到印刷页明细"])
    for sample in result.get("samples") or []:
        printed = sample.get("printed_page")
        printed_text = str(printed) if printed is not None else "空值"
        offset = sample.get("offset")
        offset_text = str(offset) if offset is not None else "空值"
        lines.append(
            f"- 物理页 {sample.get('physical_page')}: 印刷页={printed_text}；"
            f"偏移={offset_text}；置信分={sample.get('score')}；来源={sample.get('source')}"
        )
    (out_dir / "full_page_number_map.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
