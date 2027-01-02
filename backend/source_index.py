"""Local keyword search over public article URLs. No inference or evaluation labels."""
import gzip
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, unquote

ARCHIVES = {
    "www.sochfactcheck.com": ("soch", "Soch Fact Check", "Fact-check index"),
    "factly.in": ("factly", "Factly", "Fact-check index"),
    "www.thebeaverton.com": ("satire", "The Beaverton", "Satire · original article"),
    "www.nasa.gov": ("nasa", "NASA", "Primary source"),
    "science.nasa.gov": ("nasa", "NASA Science", "Primary source"),
}
INDEX = Path(__file__).with_name("publisher_urls.gz")


def stem(word):
    if len(word) >= 6 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) >= 5 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if len(word) >= 6:
        word = re.sub(r"(ing|ed)$", "", word)
    return word.rstrip("e") if len(word) >= 5 else word


def slug(url):
    return unquote(url.split("/")[-2]).replace("-", " ")


@lru_cache(maxsize=1)
def load():
    urls, postings = [], defaultdict(list)
    if INDEX.exists():
        with gzip.open(INDEX, "rt", encoding="utf8") as stream:
            for line in stream:
                url = line.strip()
                parsed = urlsplit(url)
                if parsed.scheme != "https" or parsed.netloc not in ARCHIVES or not re.fullmatch(
                        r"/[\w%-]+(?:/[\w%-]+)*/", parsed.path):
                    continue
                for word in set(map(stem, re.findall(r"[^\W_]{2,}", slug(url).casefold()))):
                    postings[word].append(len(urls))
                urls.append(url)
    return urls, dict(postings)


def weight(word):
    urls, postings = load()
    count = len(postings.get(stem(word), ()))
    return math.log((len(urls) + 1) / (count + 1)) if count else 4.0


def keywords(words, names):
    # Favor distinctive terms but keep the user's word order for the live query.
    if len(words) <= 4:
        return words
    best = sorted(words, key=lambda w: weight(w) + 3 * (w in names), reverse=True)[:3]
    return [w for w in words if w in best]


def variants(word, postings):
    yield word
    # Long names are often transliterated with a missing or extra vowel.
    if len(word) >= 8 and word.isascii():
        for i in range(1, len(word)):
            for ch in "aeiou":
                candidate = word[:i] + ch + word[i:]
                if candidate in postings:
                    yield candidate
            if word[i] in "aeiou":
                yield word[:i] + word[i+1:]


def lookup(words, source):
    urls, postings = load()
    hits = defaultdict(list)
    for key, word in {stem(w): w for w in words}.items():
        for number in {n for alt in variants(key, postings) for n in postings.get(alt, ())}:
            hits[number].append(word)
    ranked = []
    for number, matched in hits.items():
        if len(matched) < 2:
            continue
        url = urls[number]
        host = urlsplit(url).netloc
        code, name, kind = ARCHIVES[host]
        if source not in ("all", code):
            continue
        ranked.append(dict(url=url, title=slug(url).capitalize(), publisher=host,
                           name=name, kind=kind, matched=matched, citations=[],
                           claim=None, rating=None, published=None, summary=None))
    return ranked


def score(item, words):
    title = [stem(t) for t in re.findall(r"[^\W_]{2,}", item["title"].casefold())]
    pairs = set(zip(title, title[1:]))
    query = [stem(t) for t in words]
    phrase = sum(4 if any(w.isdigit() for w in pair) else 1 for pair in zip(query, query[1:]) if pair in pairs)
    # Prefer results supported by the full review over URL-only matches.
    bonus = 4 if item.get("claim") else 0
    evidence = sum(min(weight(w), 8) + 2 for w in item["matched"])
    # Repeated names and exact mission or model numbers distinguish close matches.
    bonus += sum(2 for w in item["matched"] if title.count(stem(w)) > 1)
    return (evidence + 2 * phrase + bonus) / (8 + len(title)) ** .16
