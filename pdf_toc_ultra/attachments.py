from __future__ import annotations

from pathlib import Path
import re

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

TARGET_FILENAMES = {
    "annas_archive_metadata.json.zst",
    "original_files.tar.zst",
}


def has_pdf_toc(pdf_path: Path) -> bool:
    if fitz is None:
        raise RuntimeError("PyMuPDF(fitz) is not available in current Python environment.")
    doc = None
    try:
        doc = fitz.open(str(pdf_path))
        return bool(doc.get_toc(simple=False))
    finally:
        if doc is not None:
            doc.close()


def toc_item_count(pdf_path: Path) -> int:
    if fitz is None:
        raise RuntimeError("PyMuPDF(fitz) is not available in current Python environment.")
    doc = None
    try:
        doc = fitz.open(str(pdf_path))
        return len(doc.get_toc(simple=True))
    finally:
        if doc is not None:
            doc.close()


def toc_item_stats(pdf_path: Path) -> tuple[int, int]:
    """返回书签总数和标题为纯阿拉伯数字的书签数量。"""
    if fitz is None:
        raise RuntimeError("PyMuPDF(fitz) is not available in current Python environment.")
    doc = None
    try:
        doc = fitz.open(str(pdf_path))
        toc = doc.get_toc(simple=True)
        numeric_count = sum(
            1
            for item in toc
            if len(item) > 1 and re.fullmatch(r"\d+", str(item[1]).strip())
        )
        return len(toc), numeric_count
    finally:
        if doc is not None:
            doc.close()


def pdf_page_count(pdf_path: Path) -> int:
    if fitz is None:
        raise RuntimeError("PyMuPDF(fitz) is not available in current Python environment.")
    doc = None
    try:
        doc = fitz.open(str(pdf_path))
        return int(doc.page_count)
    finally:
        if doc is not None:
            doc.close()


def clear_pdf_toc_in_place(pdf_path: Path) -> bool:
    if fitz is None:
        raise RuntimeError("PyMuPDF(fitz) is not available in current Python environment.")
    doc = None
    try:
        doc = fitz.open(str(pdf_path))
        toc = doc.get_toc(simple=False)
        if not toc:
            return False
        doc.set_toc([])
        tmp_path = pdf_path.with_suffix(pdf_path.suffix + ".tmp-clear-toc")
        doc.save(str(tmp_path), garbage=4, deflate=True)
        doc.close()
        doc = None
        tmp_path.replace(pdf_path)
        return True
    finally:
        if doc is not None:
            doc.close()


def _is_target_name(name: object) -> bool:
    return Path(str(name or "")).name.lower() in TARGET_FILENAMES


def clean_target_attachments_in_place(pdf_path: Path, remove_all: bool = False) -> int:
    if fitz is None:
        raise RuntimeError("PyMuPDF(fitz) is not available in current Python environment.")
    doc = None
    try:
        doc = fitz.open(str(pdf_path))
        names = list(doc.embfile_names() or [])
        hit_names = names if remove_all else [n for n in names if _is_target_name(n)]
        if not hit_names:
            return 0

        for name in hit_names:
            doc.embfile_del(name)

        tmp_path = pdf_path.with_suffix(pdf_path.suffix + ".tmp-clean-emb")
        doc.save(str(tmp_path), garbage=4, deflate=True)
        doc.close()
        doc = None
        tmp_path.replace(pdf_path)
        return len(hit_names)
    finally:
        if doc is not None:
            doc.close()
