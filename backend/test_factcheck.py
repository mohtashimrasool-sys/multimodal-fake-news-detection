import unittest
from unittest.mock import patch

import factcheck


def post(link="https://factly.in/example/"):
    return dict(link=link, date="2025-08-01T13:00:00",
                title={"rendered": "Council <b>school</b> policy"},
                content={"rendered": 'Claim: Schools close in London. Fact: The claim is FALSE. '
                         '<a href="https://example.org/a?x=1&amp;y=2">Source</a>'})


class FactCheckTest(unittest.TestCase):
    def test_links(self):
        with patch("factcheck.download", return_value=[post(), post()]) as get:
            result = factcheck.search("London schools council closure today")
            get.assert_called_once_with("london schools council closure")
        self.assertEqual(result["status"], "related")
        item, = result["reviews"]
        self.assertEqual(item["citations"], ["https://example.org/a?x=1&y=2"])
        self.assertEqual(item["rating"], "FALSE")
        self.assertEqual(item["title"], "Council school policy")

    def test_invalid_sources(self):
        urls = ["https://factly.in.evil.org/news/", "http://factly.in/news/",
                "https://factly.in@evil.org/news/", "javascript:alert(1)", "https://factly.in/"]
        with patch("factcheck.download", return_value=[{}, None] + [post(u) for u in urls]):
            self.assertEqual(factcheck.search("London schools")["status"], "no_match")

    def test_offline(self):
        with patch("factcheck.download", side_effect=TimeoutError):
            self.assertEqual(factcheck.search("London schools")["status"], "unavailable")

    def test_unrelated(self):
        with patch("factcheck.download", return_value=[post()]):
            self.assertEqual(factcheck.search("Seattle storm")["status"], "no_match")

    def test_short(self):
        with patch("factcheck.download") as get:
            self.assertEqual(factcheck.search("Breaking news")["status"], "need_terms")
            get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
