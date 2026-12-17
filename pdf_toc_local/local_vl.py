from __future__ import annotations

import gc
import os
from pathlib import Path
import re
import threading
from typing import Any


_VL_LOCK = threading.Lock()
_VL_CACHE: dict[str, Any] = {}

_NOISE_BLOCK_LABELS = frozenset(
    {
        "header",
        "footer",
        "number",
        "image",
        "figure",
        "footnote",
        "seal",
        "chart",
    }
)
_MD_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def get_paddleocr_vl(device: str = "gpu:0") -> Any:
    """Return a cached PaddleOCR-VL-1.8 pipeline instance with unused submodels disabled."""
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    key = device.strip() or "gpu:0"
    with _VL_LOCK:
        cached = _VL_CACHE.get(key)
        if cached is not None:
            return cached
        from paddleocr import PaddleOCRVL

        pipeline = PaddleOCRVL(
            pipeline_version="v1.8",
            device=key,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_chart_recognition=False,
            use_seal_recognition=False,
            use_queues=False,
        )
        _VL_CACHE[key] = pipeline
        return pipeline


def _extract_parsing_res_list(res: Any) -> list[dict[str, Any]]:
    """Safely extract `parsing_res_list` from a PaddleOCRVL prediction result."""
    if isinstance(res, dict):
        if isinstance(res.get("parsing_res_list"), list):
            return res["parsing_res_list"]
        inner = res.get("res")
        if isinstance(inner, dict) and isinstance(inner.get("parsing_res_list"), list):
            return inner["parsing_res_list"]
    json_attr = getattr(res, "json", None)
    if isinstance(json_attr, dict):
        if isinstance(json_attr.get("parsing_res_list"), list):
            return json_attr["parsing_res_list"]
        inner = json_attr.get("res")
        if isinstance(inner, dict) and isinstance(inner.get("parsing_res_list"), list):
            return inner["parsing_res_list"]
    try:
        mapping = dict(res)
        if isinstance(mapping.get("parsing_res_list"), list):
            return mapping["parsing_res_list"]
        inner = mapping.get("res")
        if isinstance(inner, dict) and isinstance(inner.get("parsing_res_list"), list):
            return inner["parsing_res_list"]
    except Exception:
        pass
    return []


def _block_field(block: Any, *names: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        for name in names:
            if name in block and block[name] is not None:
                return block[name]
        return default
    for name in names:
        val = getattr(block, name, None)
        if val is not None:
            return val
    return default


def format_vl_blocks_to_toc_text(blocks: list[Any]) -> str:
    """Convert PP-DocLayoutV4 + PaddleOCR-VL-1.8 blocks into clean TOC lines."""
    ordered = sorted(
        enumerate(blocks),
        key=lambda pair: (
            int(order_val)
            if (order_val := _block_field(pair[1], "block_order", "order")) is not None
            else pair[0],
            pair[0],
        ),
    )
    lines: list[str] = []
    for _, block in ordered:
        label = str(_block_field(block, "block_label", "label", default="") or "").strip().lower()
        if label in _NOISE_BLOCK_LABELS:
            continue
        content = str(_block_field(block, "block_content", "content", default="") or "")
        if not content.strip():
            continue
        for raw_line in content.splitlines():
            cleaned = _HTML_TAG_RE.sub("", raw_line).strip()
            cleaned = _MD_HEADING_PREFIX_RE.sub("", cleaned).strip()
            if cleaned:
                lines.append(cleaned)
    return "\n".join(lines)


def preload_paddleocr_vl_async(device: str = "gpu:0") -> threading.Thread:
    """Start loading PaddleOCR-VL-1.8 in a background daemon thread."""
    t = threading.Thread(
        target=get_paddleocr_vl,
        kwargs={"device": device},
        name="paddleocr-vl-preload",
        daemon=True,
    )
    t.start()
    return t


def clear_cuda_cache() -> None:
    """Release transient Paddle CUDA cache between books."""
    gc.collect()
    try:
        import paddle

        if paddle.device.is_compiled_with_cuda():
            paddle.device.cuda.empty_cache()
    except Exception:
        pass


def extract_toc_page_local_vl(image_path: Path, *, device: str = "gpu:0") -> str:
    """Run local PaddleOCR-VL-1.8 on a single TOC page image."""
    pipeline = get_paddleocr_vl(device=device)
    with _VL_LOCK:
        results = list(pipeline.predict(str(image_path)))
    blocks: list[Any] = []
    for res in results:
        blocks.extend(_extract_parsing_res_list(res))
    return format_vl_blocks_to_toc_text(blocks)
