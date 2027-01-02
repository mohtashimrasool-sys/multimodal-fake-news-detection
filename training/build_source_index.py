"""Build a local URL index from publisher sitemaps only. No evaluation data required."""
import concurrent.futures
import re
import urllib.request
import gzip
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "backend" / "publisher_urls.gz"
SITES = {
    "www.sochfactcheck.com": "sitemap_index.xml",
    "factly.in": "sitemap_index.xml",
    "www.thebeaverton.com": "sitemap_index.xml",
    "www.nasa.gov": "wp-sitemap.xml",
    "science.nasa.gov": "wp-sitemap.xml",
}


def urls(url):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FND-Research/1.0"})
            with urllib.request.urlopen(req, timeout=18) as response:
                data = response.read(16_000_000).decode()
            if "</urlset>" not in data and "</sitemapindex>" not in data:
                raise ValueError("Incomplete sitemap")
            return [s for s in re.findall(r"<loc>(.*?)</loc>", data)
                    if s.startswith("https://" + urlsplit(url).netloc + "/")]
        except (OSError, ValueError) as error:
            if attempt == 2:
                print(url, error, flush=True)
    return []


def site(host):
    maps = urls("https://" + host + "/" + SITES[host])
    maps = [m for m in maps if re.search(r"/(post-sitemap\d*|wp-sitemap-posts-(post|image-article|feature|earth-observatory|article|resource)-\d+)\.xml$", m)]
    print(host, len(maps), flush=True)
    data = set()
    for m in maps:
        data.update(s for s in urls(m) if re.fullmatch(r"/[\w%-]+(?:/[\w%-]+)*/", urlsplit(s).path)
                    and s.split("/")[-2].count("-") >= 2)
    print(host, len(data), flush=True)
    return data


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = list(pool.map(site, SITES))
    if not all(results):
        raise RuntimeError("Missing publisher sitemap")
    tmp = INDEX.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress("\n".join(sorted(set.union(*results))).encode(), mtime=0))
    tmp.replace(INDEX)
