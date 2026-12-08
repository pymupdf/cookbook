"""Run with: python -m unittest discover -s cite-claude-answers -v"""

import json
from pathlib import Path
import unittest

import pymupdf


class CitationSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(Path(__file__).with_name("notebook.ipynb").read_text(encoding="utf-8"))
        cell = next(c for c in notebook["cells"] if c.get("id") == "grounding-helpers")
        helpers = {}
        exec("".join(cell["source"]), helpers)
        cls.locate = staticmethod(helpers["locate"])

    def setUp(self):
        self.doc = pymupdf.open()
        self.addCleanup(self.doc.close)
        self.page = self.doc.new_page()

    def test_line_end_hyphens_with_and_without_a_typo(self):
        original = "Continued investment in cloud infrastructure."
        self.page.insert_text((72, 80), original)
        cases = [
            ("Continued invest-\nment in cloud infra-\nstructure.", 0),
            ("Continued invest-\nment in cloud infrastucture.", 1),
        ]
        for quote, distance in cases:
            with self.subTest(quote=quote):
                matches = self.locate(self.page, quote, max_edits=2)
                self.assertEqual(len(matches), 1)
                self.assertEqual(matches[0]["status"], "fuzzy")
                self.assertEqual(matches[0]["distance"], distance)
                self.assertEqual(matches[0]["text"], original)
                self.assertTrue(matches[0]["quads"])

    def test_short_query_after_dehyphenation(self):
        self.page.insert_text((72, 80), "ac")
        for quote in ("a-\nb", " \ta-\nb \n "):
            with self.subTest(quote=quote):
                matches = self.locate(self.page, quote, max_edits=2)
                self.assertEqual(len(matches), 1)
                self.assertEqual(matches[0]["distance"], 1)
                self.assertEqual(matches[0]["text"], "ac")

    def test_numeric_line_end_hyphen_is_not_removed(self):
        self.page.insert_text((72, 80), "1-x")
        matches = self.locate(self.page, "1-\n2", max_edits=2)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["distance"], 2)
        self.assertEqual(matches[0]["text"], "1-x\n")


if __name__ == "__main__":
    unittest.main()
