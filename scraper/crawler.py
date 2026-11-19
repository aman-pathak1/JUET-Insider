import argparse
import json
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse, parse_qsl, urlencode
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.juet.ac.in/"
USER_AGENT = "JUETCollegeChatbotResearchBot/1.0 (+educational use)"
TIMEOUT = 25
SKIP_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico",
    ".css", ".js", ".zip", ".rar", ".7z", ".mp4", ".mp3",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".exe", ".dmg", ".woff", ".woff2", ".ttf",
}
TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term",
                   "utm_content", "fbclid", "gclid"}


def normalize_url(url):
    if not url:
        return None
    url = url.strip()
    if url.startswith(("mailto:", "tel:", "javascript:", "data:")):
        return None
    parsed = urlparse(urljoin(BASE_URL, url))
    if parsed.scheme not in {"http", "https"}:
        return None
    if (parsed.hostname or "").lower() not in {"juet.ac.in", "www.juet.ac.in"}:
        return None
    query = urlencode([
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS
    ], doseq=True)
    return urlunparse(("https", "www.juet.ac.in", parsed.path or "/", "", query, ""))


def is_pdf_url(url):
    return urlparse(url).path.lower().endswith(".pdf")


def should_skip_url(url):
    return Path(urlparse(url).path.lower()).suffix in SKIP_EXTENSIONS


def load_robots_parser(session):
    robots_url = urljoin(BASE_URL, "/robots.txt")
    parser = RobotFileParser()
    try:
        response = session.get(robots_url, timeout=TIMEOUT)
        if response.status_code == 200:
            parser.parse(response.text.splitlines())
        else:
            parser.parse(["User-agent: *", "Disallow: /"])
            print(f"[STOP] robots.txt returned HTTP {response.status_code}.")
    except requests.RequestException as exc:
        parser.parse(["User-agent: *", "Disallow: /"])
        print(f"[STOP] Could not read robots.txt: {exc}")
    return parser


def extract_page_content(soup):
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for element in soup.select(
        "script, style, noscript, svg, iframe, form, nav, footer, header"
    ):
        element.decompose()
    main = (
        soup.find("main") or soup.find("article")
        or soup.select_one(
            "#content, .content, .main-content, #main, .main, .page-content"
        )
        or soup.body or soup
    )
    lines = []
    for line in main.get_text(separator="\n", strip=True).splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if line and (not lines or line != lines[-1]):
            lines.append(line)
    return title, "\n".join(lines)


def crawl(start_url, output_dir, max_pages=300, delay=1.0):
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_file = output_dir / "juet_pages.jsonl"
    pdfs_file = output_dir / "juet_pdf_urls.json"
    errors_file = output_dir / "crawl_errors.json"

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    robots = load_robots_parser(session)

    start_url = normalize_url(start_url)
    if not start_url:
        raise ValueError("Start URL must be on the JUET website.")

    queue = deque([start_url])
    queued = {start_url}
    visited, pdf_urls, errors = set(), set(), []

    with pages_file.open("w", encoding="utf-8") as pages_out:
        while queue and len(visited) < max_pages:
            current_url = queue.popleft()
            if current_url in visited:
                continue
            if not robots.can_fetch(USER_AGENT, current_url):
                print(f"[ROBOTS BLOCKED] {current_url}")
                visited.add(current_url)
                continue
            if is_pdf_url(current_url):
                pdf_urls.add(current_url)
                visited.add(current_url)
                continue
            if should_skip_url(current_url):
                visited.add(current_url)
                continue

            try:
                response = session.get(current_url, timeout=TIMEOUT)
                response.raise_for_status()
                final_url = normalize_url(response.url)
                visited.add(current_url)
                if not final_url:
                    continue

                content_type = response.headers.get("Content-Type", "").lower()
                if "application/pdf" in content_type or is_pdf_url(final_url):
                    pdf_urls.add(final_url)
                    print(f"[PDF] {final_url}")
                    time.sleep(delay)
                    continue
                if "text/html" not in content_type and "application/xhtml" not in content_type:
                    print(f"[SKIP CONTENT TYPE] {current_url} ({content_type})")
                    time.sleep(delay)
                    continue

                soup = BeautifulSoup(response.text, "lxml")
                title, text = extract_page_content(soup)
                record = {
                    "url": final_url,
                    "title": title,
                    "text": text,
                    "crawled_at": datetime.now(timezone.utc).isoformat(),
                    "status_code": response.status_code,
                }
                if text:
                    pages_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    pages_out.flush()

                print(f"[PAGE {len(visited):03d}/{max_pages}] "
                      f"{response.status_code} | {title[:75]} | {final_url}")

                for anchor in soup.find_all("a", href=True):
                    link = normalize_url(anchor["href"])
                    if not link:
                        continue
                    if is_pdf_url(link):
                        pdf_urls.add(link)
                    elif (not should_skip_url(link) and link not in visited
                          and link not in queued):
                        queued.add(link)
                        queue.append(link)

            except requests.RequestException as exc:
                visited.add(current_url)
                errors.append({"url": current_url, "error": str(exc)})
                print(f"[ERROR] {current_url}: {exc}")
            time.sleep(delay)

    pdfs_file.write_text(
        json.dumps(sorted(pdf_urls), ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    errors_file.write_text(
        json.dumps(errors, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n========== CRAWL SUMMARY ==========")
    print(f"Pages visited: {len(visited)}")
    print(f"PDF URLs found: {len(pdf_urls)}")
    print(f"Errors: {len(errors)}")
    print(f"Pages saved: {pages_file}")
    print(f"PDF list saved: {pdfs_file}")
    print(f"Errors saved: {errors_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Discover public JUET pages and PDF links."
    )
    parser.add_argument("--start-url", default=BASE_URL)
    parser.add_argument("--max-pages", type=int, default=300)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--output-dir", default="data/raw/scraped_pages")
    args = parser.parse_args()
    if args.max_pages < 1:
        parser.error("--max-pages must be at least 1")
    if args.delay < 0.5:
        parser.error("--delay must be at least 0.5 seconds")
    crawl(args.start_url, Path(args.output_dir), args.max_pages, args.delay)
