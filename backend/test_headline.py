"""Regression tests for editorial labels. No weights or personal data needed."""
import unittest
from headline import split_headline


class HeadlineTests(unittest.TestCase):
    def test_editorial_labels(self):
        body = "City opens a new library"
        for prefix in ("Breaking: ", "BREAKING NEWS: ", "[Breaking] ", "just IN! ",
                       "News Alert - ", "Developing story\u2014", "Breaking\uff1a",
                       "BREAKING: Just in: ", "Breaking:\n"):
            with self.subTest(prefix=prefix):
                clean, skipped = split_headline(prefix + body)
                self.assertEqual((clean, skipped), (body, prefix.rstrip()))
                self.assertEqual(split_headline(clean), (body, ""))

    def test_keep_meaningful_words(self):
        for text in ("Breaking the record", "Breaking news spreads quickly",
                     "Breaking Bad: the cast returns", "Just in time for spring",
                     "Police are breaking: a new story", "Breaking-news coverage",
                     "Breaking: ", "BREAKING: !!!", "Breaking: [Just in] ",
                     "The Breaking: News Alert", "Breaking!?", "New study reveals results"):
            with self.subTest(text=text):
                self.assertEqual(split_headline(text), (text.strip(), ""))

    def test_keep_body_unchanged(self):
        self.assertEqual(split_headline("Breaking:  A: Is Breaking: a label?"),
                         ("A: Is Breaking: a label?", "Breaking:"))


if __name__ == "__main__":
    unittest.main()
