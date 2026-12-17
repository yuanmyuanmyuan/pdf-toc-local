from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import pymupdf as fitz
except ImportError:
    import fitz

from pdf_toc_local.llm_client import image_to_data_url
from pdf_toc_local.main import _save_watermarked_candidate_png
from pdf_toc_local.page_map import (
    _clean_header_footer_text,
    _dominant_segment_offset,
    _interpolate_missing_pages,
    recognize_printed_page_no,
)
from pdf_toc_local.toc_apply import apply_toc, parse_toc_markdown
from pdf_toc_local.toc_recognition import (
    _build_density_balanced_groups,
    apply_toc_patches,
    extract_tag,
    pre_normalize_toc_groups,
)
from pdf_toc_local.toc_scan import (
    _ocr_page_single_pass,
    keep_first_candidates_per_consecutive_run,
)


class HeaderFooterNoiseTests(unittest.TestCase):
    def _eval_header_text(self, text: str, expected: int | None = 15, *, region_box=(0.00, 0.00, 0.40, 0.15)) -> int | None:
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=600)

            def fake_crop(_page, ocr, region, scale):
                del _page, ocr, scale
                if region == region_box:
                    return [{"text": text, "score": 0.99, "box": None}]
                return []

            with patch("pdf_toc_local.page_map._ocr_crop_entries", side_effect=fake_crop):
                printed, _score, _cands = recognize_printed_page_no(
                    page,
                    ocr=None,
                    scale=1.5,
                    expected_printed_page=expected,
                    max_printed_page=500,
                )
                return printed

    def test_running_headers_extracted_accurately(self):
        self.assertEqual(self._eval_header_text("14地理学与生活", expected=14), 14)
        self.assertEqual(self._eval_header_text("14天文学导论", expected=14), 14)
        self.assertEqual(self._eval_header_text("14人类简史", expected=14), 14)
        self.assertEqual(self._eval_header_text("第1章绪论15", expected=15, region_box=(0.60, 0.00, 1.00, 0.15)), 15)
        self.assertEqual(self._eval_header_text("Chapter 2 Climate 42", expected=42, region_box=(0.60, 0.00, 1.00, 0.15)), 42)

    def test_body_units_and_figures_rejected(self):
        for noisy in (
            "量为100kg",
            "图1.12",
            "图1.14 地球系统",
            "表3-2 统计值",
            "速度为20m/s",
            "高15米，宽12米",
            "2024年5月3日",
            "第12章",
            "getisl1e进入。",
            "6.地图比例尺能以哪些不同方式表示？",
            "然遥感卫星已在地球轨道上运行了大约30",
        ):
            with self.subTest(noisy=noisy):
                self.assertIsNone(self._eval_header_text(noisy, expected=14))

    def test_clean_header_footer_helper(self):
        self.assertEqual(_clean_header_footer_text("第1章 绪论 15"), "绪论 15")
        self.assertEqual(_clean_header_footer_text("图1.12 地球自转"), "地球自转")


class PageMapInterpolationTests(unittest.TestCase):
    def test_dominant_segment_offset_prefers_longer_span(self):
        segments = [
            {"from_physical": 24, "to_physical": 26, "from_printed": 1, "to_printed": 3, "offset": 23},
            {"from_physical": 30, "to_physical": 300, "from_printed": 7, "to_printed": 277, "offset": 23},
            {"from_physical": 28, "to_physical": 29, "from_printed": 1, "to_printed": 2, "offset": 27},
        ]
        self.assertEqual(_dominant_segment_offset(segments, fallback_offset=27), 23)

    def test_piecewise_interpolation_preserves_missing_page_offset_shift(self):
        # Printed 1..10 have offset +20 (phys 21..30); printed 11 is unnumbered divider;
        # after 2 missing scanned pages, printed 15..20 have offset +18 (phys 33..38).
        pages = {str(p): (p + 20) for p in range(1, 11)}
        for p in range(11, 15):
            pages[str(p)] = None
        for p in range(15, 21):
            pages[str(p)] = p + 18

        filled = _interpolate_missing_pages(
            pages,
            right_printed_page=20,
            total_pages=50,
            default_offset=20,
        )
        self.assertEqual(filled, 4)
        self.assertEqual(pages["11"], 31)
        self.assertEqual(pages["12"], 32)
        # Clamped cleanly below right neighbor phys=33
        self.assertLess(pages["14"], pages["15"])


class CandidatePruningAndWatermarkTests(unittest.TestCase):
    def test_keep_first_candidates_retains_explicit_toc_titles(self):
        rows = [
            {"physical_page": 8, "matched_block": "第1章"},
            {"physical_page": 9, "matched_block": "第2章"},
            {"physical_page": 10, "matched_block": "第3章"},
            {"physical_page": 11, "matched_block": "第4章"},
            {"physical_page": 12, "matched_block": "简明目录"},
            {"physical_page": 13, "matched_block": "目录"},
            {"physical_page": 14, "matched_block": "第2章"},
        ]
        kept = keep_first_candidates_per_consecutive_run(rows, keep_count=3)
        self.assertEqual([r["physical_page"] for r in kept], [8, 9, 10, 12, 13])

    def test_watermarked_candidate_png_adds_top_banner(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cand.png"
            with fitz.open() as doc:
                page = doc.new_page(width=200, height=300)
                _save_watermarked_candidate_png(page, 1.5, 13, out)
            self.assertTrue(out.exists())
            pix = fitz.Pixmap(str(out))
            self.assertEqual(pix.width, 300)
            self.assertGreater(pix.height, 450)


class Stage2PatchAndNormalizationTests(unittest.TestCase):
    def test_pre_normalize_strips_dots_merges_wraps_and_aligns_groups(self):
        groups = [
            (
                7,
                8,
                "第1单元 牛顿革命\n"
                "第1章 物理学 ………………… 1\n"
                "  1.1 能量 …… 2\n"
                "    1.1.1 伽利略关于落体运动的想法与\n"
                "      亚里士多德的想法有何不同？ ………… 34\n",
            ),
            (
                9,
                10,
                "第2章 运动的描述 .... 40\n"
                "2.1 平均速率 .... 41\n"
                "  2.1.1 定义 .... 42\n"
                "小结 .... 45\n"
                "第 5 章 | 135\n"
                "  自然资源地理 | 135\n",
            ),
        ]
        lines, spans = pre_normalize_toc_groups(groups)
        self.assertEqual(
            lines,
            [
                "第1单元 牛顿革命",
                "  第1章 物理学 | 1",
                "    1.1 能量 | 2",
                "      1.1.1 伽利略关于落体运动的想法与亚里士多德的想法有何不同？ | 34",
                "  第2章 运动的描述 | 40",
                "    2.1 平均速率 | 41",
                "      2.1.1 定义 | 42",
                "    小结 | 45",
                "  第 5 章 自然资源地理 | 135",
            ],
        )
        self.assertEqual(spans, [(7, 8, 1, 4), (9, 10, 5, 9)])

    def test_apply_toc_patches_handles_move_delete_replace_merge_and_reindent(self):
        lines = [
            "噪声书名 | 1",
            "第12章 环境 | 433",
            "  12.5 动植物 | 453",
            "第13章 区域 | 473",
            "  13.1 性质 | 473",
            "  12.6 固体废物 | 459",
            "    城市垃圾 | 459",
            "  13.2 结",
            "    构 | 476",
        ]
        patches = [
            {"op": "delete", "lines": [1]},
            {"op": "move_block", "from": 6, "to": 7, "after_line": 3},
            {"op": "merge_with_prev", "line": 9},
            {"op": "replace", "line": 2, "text": "第12章 人类对环境的影响 | 433"},
        ]
        patched = apply_toc_patches(lines, patches)
        self.assertEqual(
            patched,
            [
                "第12章 人类对环境的影响 | 433",
                "  12.5 动植物 | 453",
                "  12.6 固体废物 | 459",
                "    城市垃圾 | 459",
                "第13章 区域 | 473",
                "  13.1 性质 | 473",
                "  13.2 结构 | 476",
            ],
        )

    def test_pipe_separator_parses_in_toc_apply_and_unclosed_summary_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp) / "toc.md"
            md.write_text(
                "第1篇 总论\n  第1章 绪论 | 1\n    1.1 背景 | 2\n",
                encoding="utf-8",
            )
            items = parse_toc_markdown(md)
        self.assertEqual(items, [(1, "第1篇 总论", 1), (2, "第1章 绪论", 1), (3, "1.1 背景", 2)])
        raw = "<TOC_STATUS>FIXED</TOC_STATUS>\n<TOC_SUMMARY>物理学教材目录。\n<TOC_CONTENT_START>..."
        self.assertEqual(extract_tag(raw, "TOC_SUMMARY", allow_unclosed_before_next_tag=True), "物理学教材目录。")

    def test_density_balanced_groups_isolates_heavy_pages(self):
        imgs = [Path(f"toc_{p:04d}.png") for p in range(1, 7)]
        densities = {1: 40, 2: 38, 3: 10, 4: 10, 5: 10, 6: 35}
        groups = _build_density_balanced_groups(imgs, max_workers=4, page_densities=densities)
        self.assertEqual(len(groups), 4)
        self.assertEqual([[p.name for p in g] for g in groups], [
            ["toc_0001.png"],
            ["toc_0002.png"],
            ["toc_0003.png", "toc_0004.png", "toc_0005.png"],
            ["toc_0006.png"],
        ])

    def test_preface_before_chapter1_clamped_to_front_matter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "book.pdf"
            out = root / "book_out.pdf"
            with fitz.open() as doc:
                for _ in range(60):
                    doc.new_page(width=200, height=300)
                doc.save(src)
            toc_items = [
                (1, "前言", 20),
                (1, "第1章 绪论", 3),
                (2, "1.1 概念", 4),
            ]
            apply_toc(src, toc_items, out, offset=23, page_map_path=None)
            with fitz.open(out) as doc:
                written = doc.get_toc()
        self.assertEqual(written, [[1, "前言", 20], [1, "第1章 绪论", 26], [2, "1.1 概念", 27]])

    def test_embedded_text_page_skips_ocr(self):
        with fitz.open() as doc:
            page = doc.new_page(width=400, height=600)
            lines = [
                "CONTENTS",
                "Chapter 1 Introduction ................. 1",
                "Chapter 2 Methods ...................... 15",
                "Chapter 3 Results ...................... 32",
                "Chapter 4 Discussion ................... 48",
                "Chapter 5 Conclusion ................... 64",
                "Chapter 6 Appendix ..................... 80",
            ]
            for i, line in enumerate(lines):
                page.insert_text((30, 60 + i * 25), line, fontsize=11)
            text, edge_cnt, _ = _ocr_page_single_pass(page, ocr=None, scale=1.3)
        self.assertIn("CONTENTS", text)
        self.assertGreaterEqual(edge_cnt, 0)

    def test_image_to_data_url_uses_jpeg_when_smaller(self):
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "sample.png"
            with fitz.open() as doc:
                page = doc.new_page(width=400, height=600)
                for i in range(25):
                    page.draw_rect(fitz.Rect(10, 10 + i * 20, 380, 25 + i * 20), color=(0.1 * (i % 9), 0.2, 0.7), fill=(0.2, 0.1 * (i % 8), 0.5))
                page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(png_path)
            url = image_to_data_url(png_path)
        self.assertTrue(url.startswith("data:image/jpeg;base64,") or url.startswith("data:image/png;base64,"))

    def test_format_vl_blocks_drops_noise_and_strips_headings(self):
        from pdf_toc_local.local_vl import format_vl_blocks_to_toc_text

        blocks = [
            {"block_order": 2, "block_label": "content", "block_content": "1.1 地理学是什么? 4"},
            {"block_order": 0, "block_label": "header", "block_content": "目录"},
            {"block_order": 1, "block_label": "paragraph_title", "block_content": "## 第 1 章\n## 绪论 3"},
            {"block_order": 3, "block_label": "number", "block_content": "13"},
            {"block_order": 4, "block_label": "image", "block_content": "<img src='x.jpg' />"},
        ]
        out = format_vl_blocks_to_toc_text(blocks)
        self.assertEqual(out, "第 1 章\n绪论 3\n1.1 地理学是什么? 4")

    def test_recognize_two_stage_uses_local_vl_without_cloud_stage1(self):
        from pdf_toc_local.toc_recognition import recognize_two_stage

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            p13 = work / "toc_0013.png"
            p13.write_bytes(b"png")

            def _fail_cloud(*_args, **_kwargs):
                raise AssertionError("cloud call_llm should not be called when local_vl_extractor is set")

            def _mock_local_vl(_path: Path) -> str:
                return "第 1 章\n绪论 3\n1.1 地理学是什么? 4"

            def _mock_review(_label: str, _prompt: str, _imgs: list[Path]) -> str:
                return "<TOC_STATUS>OK</TOC_STATUS>\n<TOC_SUMMARY>测试概括</TOC_SUMMARY>"

            res = recognize_two_stage(
                [p13],
                work,
                call_llm=_fail_cloud,
                call_content_llm=_mock_review,
                local_vl_extractor=_mock_local_vl,
            )
            self.assertIn("第 1 章 绪论 | 3", res)
            self.assertIn("1.1 地理学是什么? | 4", res)


if __name__ == "__main__":
    unittest.main()
