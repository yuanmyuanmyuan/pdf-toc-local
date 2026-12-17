import unittest
from pathlib import Path

from pdf_toc_ultra.main import _safe_dir_name, output_pdf_path


class PathSafetyTests(unittest.TestCase):
    def test_trailing_space_in_pdf_stem_is_stripped_for_folder(self) -> None:
        out_root = Path("F:/test_out")
        out_pdf = output_pdf_path(out_root, "心理学与生活（第19版） (理查德·格里格) .pdf")
        self.assertFalse(out_pdf.parent.name.endswith(" "))
        self.assertEqual(out_pdf.parent.name, "心理学与生活（第19版） (理查德·格里格)")

    def test_trailing_dots_and_spaces_stripped(self) -> None:
        self.assertEqual(_safe_dir_name("book title . "), "book title")
        self.assertEqual(_safe_dir_name("   ...  "), "untitled")


if __name__ == "__main__":
    unittest.main()
