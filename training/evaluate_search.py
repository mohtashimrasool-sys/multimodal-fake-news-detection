"""Score the unedited headlines against their separately stored reference URLs."""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import factcheck


def canonical(url):
    return url.rstrip("/").replace("https://thebeaverton.com/", "https://www.thebeaverton.com/")


def rank(expected, urls):
    return next((i for i, url in enumerate(urls, 1) if canonical(url) == canonical(expected)), 0)


def run(headline):
    result = factcheck.search(headline, "all")
    return [item["url"] for item in result["reviews"]], result


def main():
    with (ROOT / "training/external_news/results.csv").open(encoding="utf8") as stream:
        cases = list(csv.DictReader(stream))
    baseline = ROOT / "training/data/base.jsonl"
    before = {q: (urls, offline) for q, urls, offline in map(json.loads, baseline.read_text().splitlines())} if baseline.exists() else {}
    factcheck.index.load()
    with ThreadPoolExecutor(2) as pool, (ROOT / "docs/search_results.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["headline", "category", "expected", "original_rank", "original_unavailable", "keywords", "rank", "unavailable", "returned_urls"])
        for case, (urls, result) in zip(cases, pool.map(run, [c["input"] for c in cases])):
            headline, expected = case["input"], case["source"]
            old, offline = before.get(headline, ([], []))
            writer.writerow([headline, case["reference"], expected, rank(expected, old) if headline in before else "",
                             "|".join(offline), " ".join(result["keywords"]), rank(expected, urls),
                             "|".join(result["unavailable"]), "|".join(urls)])
            stream.flush()


if __name__ == "__main__":
    main()
