"""Optional live publisher search. Never changes prediction scores."""
import html
import http.client
import json
import re
from datetime import date
from urllib.parse import urlencode, urlsplit

HOST = "factly.in"
LIMIT = 2_000_000
STOP = set("a an the to from of in at by and or for is are was were this that these those it "
           "has have had with about on as not will be been after before their new news breaking "
           "shows show photo image video claim viral says said says did does do".split())


def terms(text):
    return list(dict.fromkeys(w for w in re.findall(r"[^\W_]+", text.casefold())
                              if len(w) > 1 and w not in STOP))


def clean(value):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value)).split())


def download(query):
    # Fixed HTTPS origin, no redirects, credentials, cookies or user-selected hosts.
    params = urlencode(dict(search=query, per_page=12,
                            _fields="id,date,link,title,content"))
    conn = http.client.HTTPSConnection(HOST, timeout=7)
    try:
        conn.request("GET", "/wp-json/wp/v2/posts?" + params,
                     headers={"Accept": "application/json", "User-Agent": "FND-Research/1.0"})
        response = conn.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "application/json":
            raise ValueError("Unexpected publisher response")
        raw = response.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError("Response too large")
        posts = json.loads(raw)
        if not isinstance(posts, list):
            raise ValueError("Invalid response")
        return posts
    finally:
        conn.close()


def review(post, keywords):
    url = post["link"]
    if not isinstance(url, str) or re.search(r"[\s\\\x00-\x1f]", url):
        return None
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc != HOST or parsed.query or
            parsed.fragment or not re.fullmatch(r"/[\w%-]+/", parsed.path)):
        return None
    title = clean(post["title"]["rendered"])
    text = clean(post["content"]["rendered"])
    match = re.search(r"\bClaim\s*:\s*(.{8,620}?)\s*\bFact\s*:\s*(.{12,1800})", text, re.I)
    if not match or not title:
        return None
    claim, finding = match.groups()
    # Only attribute explicit ratings to the article's claim.
    rating = re.search(r"(?:claim|post|statement|information)[^.]{0,60}?\b(?:is|was)\s+(PARTLY TRUE|PARTIALLY TRUE|MISLEADING|FALSE|TRUE)\s*[.!]", finding)
    overlap = keywords.intersection(terms(title + " " + claim))
    if len(overlap) < 2:
        return None
    links = re.findall(r"""<a\b[^>]*?\bhref\s*=\s*["'](https?://[^"']{1,2048})["']""",
                       post["content"]["rendered"], re.I)
    return dict(citations=list(dict.fromkeys(html.unescape(link) for link in links))[:100],
                title=title[:300], url=url, publisher=HOST,
                published=date.fromisoformat(post["date"][:10]).isoformat(),
                claim=claim, rating=rating[1] if rating else None,
                matched=sorted(overlap))


def search(text):
    words = terms(text)
    if len(words) < 2:
        return {"status": "need_terms", "reviews": []}
    try:
        posts = download(" ".join(words[:4]))
    except (OSError, http.client.HTTPException, ValueError):
        return {"status": "unavailable", "reviews": []}
    found = {}
    for post in posts:
        try:
            item = review(post, set(words))
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
        if item:
            found[item["url"]] = item
    results = sorted(found.values(), key=lambda r: len(r["matched"]), reverse=True)[:3]
    return {"status": "related" if results else "no_match", "reviews": results}
