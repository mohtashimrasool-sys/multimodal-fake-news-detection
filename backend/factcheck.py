"""Optional live publisher search. Never changes prediction scores."""
from concurrent.futures import ThreadPoolExecutor
import source_index as index
import html
import http.client
import json
import re
from datetime import date
from urllib.parse import urlencode, urlsplit

SOURCES = {
    "soch": ("www.sochfactcheck.com", "posts", "Soch Fact Check"),
    "factly": ("factly.in", "posts", "Factly"),
    "factcheck": ("www.factcheck.org", "posts", "FactCheck.org"),
    "science": ("science.feedback.org", "sf_review", "Science Feedback"),
}
OPTIONS = set(SOURCES) | {"nasa", "satire", "all"}
POOL = ThreadPoolExecutor(max_workers=8)
LIMIT = 2_000_000
STOP = set("a an the to from of in at by and or for is are was were this that these those it "
           "has have had with about on as not will be been after before their new news breaking "
           "shows show photo image video claim viral says said did does do across before after out over off up during".split())


def terms(text):
    return list(dict.fromkeys(w for w in re.findall(r"[^\W_]+", text.casefold())
                              if len(w) > 1 and w not in STOP))


def clean(value):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value)).split())


def read_json(host, path):
    conn = http.client.HTTPSConnection(host, timeout=7)
    try:
        conn.request("GET", path, headers={"Accept": "application/json", "User-Agent": "FND-Research/1.0"})
        response = conn.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "application/json":
            raise ValueError("Unexpected publisher response")
        raw = response.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError("Response too large")
        return json.loads(raw)
    finally:
        conn.close()


def download(query, source):
    host, collection, _ = SOURCES[source]
    # Fixed HTTPS origin, no redirects, credentials, cookies or user-selected hosts.
    params = urlencode(dict(search=query, per_page=12,
                            _fields="id,date,link,title,content,excerpt"))
    posts = read_json(host, f"/wp-json/wp/v2/{collection}?" + params)
    if not isinstance(posts, list):
        raise ValueError("Invalid response")
    return posts


SPACE = set("rocket rockets space spacex astronaut astronauts artemis iss spacecraft shuttle "
            "crew orbit satellite launch rover telescope nasa lunar mars aurora".split())


def nasa_images(words, selected):
    params = urlencode(dict(q=" ".join(selected), media_type="image"))
    try:
        data = read_json("images-api.nasa.gov", "/search?" + params)
        records = data["collection"]["items"]
        if not isinstance(records, list):
            raise ValueError("Invalid image catalog")
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return {"status": "unavailable", "reviews": []}
    results = []
    for record in records:
        try:
            meta = record["data"][0]
            ident = meta["nasa_id"]
            if not re.fullmatch(r"[\w.-]+", ident) or ident in (".", ".."):
                continue
            title = clean(meta["title"])
            description = clean(meta.get("description", ""))
            matched = sorted(set(words).intersection(terms(title + " " + description)))
            if len(matched) >= 2:
                results.append(dict(url="https://images.nasa.gov/details/" + ident,
                                    title=title[:300], publisher="images.nasa.gov",
                                    name="NASA Images", matched=matched, citations=[],
                                    published="Primary source · Image archive", claim=None,
                                    rating=None, summary=description[:320]))
        except (KeyError, IndexError, TypeError, AttributeError):
            continue
    return {"status": "related" if results else "no_match", "reviews": results[:3]}


def review(post, keywords, source):
    host, _, name = SOURCES[source]
    url = post["link"]
    if not isinstance(url, str) or re.search(r"[\s\\\x00-\x1f]", url):
        return None
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc != host or parsed.query or
            parsed.fragment or not re.fullmatch(r"/[\w%-]+(?:/[\w%-]+)*/", parsed.path)):
        return None
    title = clean(post["title"]["rendered"])
    text = clean(post["content"]["rendered"])
    match = re.search(r"\bClaim\s*:\s*(.{8,620}?)\s*\bFact\s*:\s*(.{12,1800})", text, re.I)
    if not title or (not match and source in ("factly", "soch")):
        return None
    if match:
        claim, finding = match.groups()
        summary = None
    else:
        # Article text may discuss several claims. Never infer a verdict from it.
        claim, finding = None, ""
        excerpt = clean(post.get("excerpt", {}).get("rendered", "")) or text
        summary = excerpt[:320] + ("…" if len(excerpt) > 320 else "")
    # Only attribute explicit ratings to the article's claim.
    rating = re.search(r"(?:claim|post|statement|information)[^.]{0,60}?\b(?:is|was)\s+(PARTLY TRUE|PARTIALLY TRUE|MISLEADING|FALSE|TRUE)\s*[.!]", finding)
    overlap = keywords.intersection(terms(title + " " + (claim or summary)))
    if len(overlap) < 2:
        return None
    links = re.findall(r"""<a\b[^>]*?\bhref\s*=\s*["'](https?://[^"']{1,2048})["']""",
                       post["content"]["rendered"], re.I)
    return dict(citations=list(dict.fromkeys(html.unescape(link) for link in links))[:100],
                title=title[:300], url=url, publisher=host, name=name, summary=summary,
                published=date.fromisoformat(post["date"][:10]).isoformat(),
                claim=claim, rating=rating[1] if rating else None,
                matched=sorted(overlap))


def search_one(words, source, selected):
    if len(words) < 2:
        return {"status": "need_terms", "reviews": []}
    try:
        posts = download(" ".join(selected), source)
    except (OSError, http.client.HTTPException, ValueError):
        return {"status": "unavailable", "reviews": []}
    found = {}
    for post in posts:
        try:
            item = review(post, set(words), source)
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
        if item:
            found[item["url"]] = item
    return {"status": "related" if found else "no_match", "reviews": list(found.values())}


def search(text, source="factly"):
    if source not in OPTIONS:
        raise ValueError("Unknown publisher")
    words = terms(re.sub(r"(?<=\w)/(?=\w)", "", text))
    if len(words) < 2:
        return {"status": "need_terms", "reviews": []}
    live = [key for key in SOURCES if source in (key, "all")]
    names = set(re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", text))
    selected = index.keywords(words, {w.lower() for w in names})
    futures = {key: POOL.submit(search_one, words, key, selected) for key in live}
    if source in ("all", "nasa") and SPACE.intersection(words):
        futures["images"] = POOL.submit(nasa_images, words, selected)
        live.append("images")
    found = {x["url"]: x for x in index.lookup(words, source)}
    unavailable = []
    for key, future in futures.items():
        result = future.result()
        if result["status"] == "unavailable":
            unavailable.append("NASA Images" if key == "images" else SOURCES[key][2])
        for item in result["reviews"]:
            old = found.get(item["url"])
            if old:
                item["matched"] = sorted(set(old["matched"] + item["matched"]))
            found[item["url"]] = item
    items = sorted(found.values(), key=lambda item: index.score(item, words), reverse=True)
    status = "related" if items else "no_match"
    if not items and ((live and len(unavailable) == len(live)) or
                      (not live and not index.INDEX.exists())):
        status = "unavailable"
    return {"status": status, "reviews": items[:8], "unavailable": unavailable,
            "keywords": selected, "live": bool(live)}
