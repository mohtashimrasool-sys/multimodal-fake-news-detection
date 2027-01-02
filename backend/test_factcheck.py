import unittest
from unittest.mock import patch

import factcheck


def post(link="https://factly.in/example/"):
    return dict(link=link, date="2025-08-01T13:00:00",
                title={"rendered": "Council <b>school</b> policy"},
                content={"rendered": 'Claim: Schools close in London. Fact: The claim is FALSE. '
                         '<a href="https://example.org/a?x=1&amp;y=2">Source</a>'})


class FactCheckTest(unittest.TestCase):
    def setUp(self):
        # Isolate the live adapter fixtures from the optional on-disk archive.
        fake = patch("source_index.load", return_value=([], {}))
        fake.start()
        self.addCleanup(fake.stop)

    def test_partial_failure(self):
        def fetch(query, source):
            if source == "soch":
                return [post("https://www.sochfactcheck.com/example/"), post()]
            raise TimeoutError
        with patch("factcheck.download", side_effect=fetch):
            result = factcheck.search("London schools", "all")
        self.assertEqual(result["status"], "related")
        self.assertEqual([r["name"] for r in result["reviews"]], ["Soch Fact Check"])
        self.assertCountEqual(result["unavailable"], ["Factly", "Science Feedback", "FactCheck.org"])

    def test_summary_without_rating(self):
        article = post("https://www.factcheck.org/2025/08/example/")
        article["content"]["rendered"] = "The claim is FALSE."
        with patch("factcheck.download", return_value=[article]):
            item, = factcheck.search("council school", "factcheck")["reviews"]
        self.assertEqual(item["summary"], "The claim is FALSE.")
        self.assertIsNone(item["rating"])

    def test_links(self):
        with patch("factcheck.download", return_value=[post(), post()]) as get:
            result = factcheck.search("London schools council closure")
            get.assert_called_once_with("london schools council closure", "factly")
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


class ArchiveTest(unittest.TestCase):
    def test_index_survives_outage(self):
        with patch("factcheck.download", side_effect=TimeoutError):
            data = factcheck.search("climate change", "all")
        self.assertEqual(data["status"], "related")
        self.assertTrue(data["unavailable"])
        self.assertTrue(all(x["rating"] is None for x in data["reviews"]))

    def test_local_source_selection(self):
        with patch("factcheck.download") as remote:
            data = factcheck.search("climate change", "nasa")
            remote.assert_not_called()
        self.assertTrue(data["reviews"])
        self.assertTrue(all(x["publisher"].endswith(".nasa.gov") for x in data["reviews"]))

    def test_catalog_metadata(self):
        valid = dict(nasa_id="TEST-123", title="Rocket launch", description="Launch day")
        records = [{"data": [valid]}, {"data": [dict(valid, nasa_id="../bad")]}]
        with patch("factcheck.read_json", return_value={"collection": {"items": records}}):
            data = factcheck.nasa_images(["rocket", "launch"], ["rocket", "launch"])
        item, = data["reviews"]
        self.assertEqual(item["url"], "https://images.nasa.gov/details/TEST-123")
        self.assertIsNone(item["rating"])

    def test_satire_is_labeled(self):
        with patch("factcheck.read_json") as remote:
            data = factcheck.search("Canadian hockey", "satire")
            remote.assert_not_called()
        self.assertTrue(data["reviews"])
        self.assertTrue(all("Satire" in x["kind"] for x in data["reviews"]))

    def test_query_limit(self):
        with patch("factcheck.download", return_value=[]) as remote:
            data = factcheck.search("Several people discuss a financial report in Islamabad", "soch")
            remote.assert_called_once_with(" ".join(data["keywords"]), "soch")
        self.assertLessEqual(len(data["keywords"]), 4)
        self.assertIn("islamabad", data["keywords"])


if __name__ == "__main__":
    unittest.main()
