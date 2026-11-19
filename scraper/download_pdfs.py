import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, unquote
from urllib.robotparser import RobotFileParser

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
URLS_FILE = PROJECT_ROOT / "data" / "raw" / "scraped_pages" / "juet_pdf_urls.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "pdfs"
MANIFEST_FILE = OUTPUT_DIR / "download_manifest.json"
FAILURES_FILE = OUTPUT_DIR / "download_failures.json"

ALLOWED_HOSTS = {"juet.ac.in", "www.juet.ac.in"}
USER_AGENT = "JUETCollegeChatbotResearchBot/1.0"


def load_urls(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"PDF URL list not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    # Supports either ["url", ...] or {"pdf_urls": ["url", ...]}.
    if isinstance(data, dict):
        for key in ("pdf_urls", "urls", "pdfs", "links"):
            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise ValueError("URL JSON must be a list, or an object containing pdf_urls/urls/pdfs/links.")

    urls = []
    for item in data:
        if isinstance(item, str):
            url = item.strip()
        elif isinstance(item, dict):
            url = str(item.get("url") or item.get("href") or "").strip()
        else:
            continue

        if url:
            urls.append(url)

    # Keep order while removing duplicates.
    return list(dict.fromkeys(urls))


def allowed_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ALLOWED_HOSTS


def robots_allowed(session: requests.Session, url: str, cache: dict[str, RobotFileParser]) -> bool:
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in cache:
        robots_url = f"{origin}/robots.txt"
        parser = RobotFileParser()
        parser.set_url(robots_url)
        try:
            response = session.get(robots_url, timeout=15)
            if response.status_code != 200:
                # Fail closed: do not crawl/download when robots.txt cannot be checked.
                print(f"[SKIP] Cannot verify robots.txt ({response.status_code}): {robots_url}")
                cache[origin] = None
            else:
                parser.parse(response.text.splitlines())
                cache[origin] = parser
        except requests.RequestException as exc:
            print(f"[SKIP] Cannot verify robots.txt: {robots_url} ({exc})")
            cache[origin] = None

    parser = cache[origin]
    return parser is not None and parser.can_fetch(USER_AGENT, url)


def safe_filename(url: str) -> str:
    raw_name = unquote(Path(urlparse(url).path).name) or "document.pdf"
    raw_name = re.sub(r"[^\w.\-]+", "_", raw_name, flags=re.UNICODE).strip("._")
    if not raw_name.lower().endswith(".pdf"):
        raw_name += ".pdf"
    if len(raw_name) > 120:
        stem = Path(raw_name).stem[:100]
        raw_name = f"{stem}.pdf"
    return raw_name or "document.pdf"


def unique_destination(url: str, output_dir: Path, used_names: set[str]) -> Path:
    name = safe_filename(url)
    key = name.lower()
    if key in used_names or (output_dir / name).exists():
        stem = Path(name).stem
        suffix = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
        name = f"{stem}_{suffix}.pdf"
    used_names.add(name.lower())
    return output_dir / name


def download_one(
    session: requests.Session,
    url: str,
    output_dir: Path,
    robots_cache: dict,
    used_names: set[str],
    max_mb: int,
    delay: float,
) -> dict:
    record = {
        "source_url": url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    if not allowed_host(url):
        raise ValueError("URL host is not an allowed JUET domain.")

    if not robots_allowed(session, url, robots_cache):
        raise PermissionError("Blocked by robots.txt or robots.txt could not be verified.")

    time.sleep(delay)
    response = session.get(url, stream=True, timeout=(15, 60), allow_redirects=True)
    try:
        response.raise_for_status()

        final_url = response.url
        if not allowed_host(final_url):
            raise ValueError(f"Redirected outside JUET domain: {final_url}")

        if not robots_allowed(session, final_url, robots_cache):
            raise PermissionError("Final URL is blocked by robots.txt.")

        content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > max_mb * 1024 * 1024:
            raise ValueError(f"File exceeds size limit ({max_mb} MB).")

        destination = unique_destination(final_url, output_dir, used_names)
        temp_path = destination.with_suffix(destination.suffix + ".part")
        total = 0
        header = b""

        try:
            with temp_path.open("wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 128):
                    if not chunk:
                        continue
                    if len(header) < 5:
                        header += chunk[: 5 - len(header)]
                    total += len(chunk)
                    if total > max_mb * 1024 * 1024:
                        raise ValueError(f"File exceeded size limit ({max_mb} MB) while downloading.")
                    file.write(chunk)

            if not header.startswith(b"%PDF-"):
                raise ValueError(f"Response is not a valid PDF (Content-Type: {content_type or 'unknown'}).")

            temp_path.replace(destination)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

        record.update({
            "final_url": final_url,
            "file_path": str(destination.relative_to(PROJECT_ROOT)),
            "filename": destination.name,
            "content_type": content_type,
            "size_bytes": total,
            "status": "downloaded",
        })
        print(f"[OK] {destination.name} ({total / 1024:.1f} KB)")
        return record
    finally:
        response.close()


def main():
    parser = argparse.ArgumentParser(description="Download discovered JUET PDFs safely.")
    parser.add_argument("--input", type=Path, default=URLS_FILE, help="JSON file containing PDF URLs")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="PDF output directory")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between downloads in seconds (minimum 0.5)")
    parser.add_argument("--max-mb", type=int, default=50, help="Maximum allowed size per PDF")
    parser.add_argument("--limit", type=int, default=0, help="Download only first N URLs; 0 means all")
    args = parser.parse_args()

    if args.delay < 0.5:
        parser.error("--delay must be at least 0.5 seconds")
    if args.max_mb < 1:
        parser.error("--max-mb must be at least 1")

    urls = load_urls(args.input)
    if args.limit > 0:
        urls = urls[:args.limit]

    args.output.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*;q=0.8"})

    robots_cache = {}
    used_names = set()
    successes = []
    failures = []

    print(f"Found {len(urls)} unique PDF URLs.")
    for index, url in enumerate(urls, start=1):
        print(f"[{index}/{len(urls)}] {url}")
        try:
            successes.append(
                download_one(
                    session=session,
                    url=url,
                    output_dir=args.output,
                    robots_cache=robots_cache,
                    used_names=used_names,
                    max_mb=args.max_mb,
                    delay=args.delay,
                )
            )
        except Exception as exc:
            failure = {
                "source_url": url,
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "error": str(exc),
            }
            failures.append(failure)
            print(f"[FAILED] {exc}")

    manifest_path = args.output / "download_manifest.json"
    failures_path = args.output / "download_failures.json"
    manifest_path.write_text(json.dumps(successes, indent=2, ensure_ascii=False), encoding="utf-8")
    failures_path.write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nDownload summary")
    print(f"Successful: {len(successes)}")
    print(f"Failed/skipped: {len(failures)}")
    print(f"PDF folder: {args.output}")
    print(f"Manifest: {manifest_path}")
    print(f"Failures: {failures_path}")


if __name__ == "__main__":
    main()
