#!/usr/bin/env python3
"""
juet_pdf_extract.py  --  high-fidelity PDF -> RAG chunks pipeline (text-layer PDFs).

Usage
-----
    pip install pymupdf            # required
    pip install pdfplumber         # optional (per-page table-count cross-check)
    python juet_pdf_extract.py data/raw/ -o data/processed/juet_extraction_fresh  # PDFs + Odd/Even JSON/CSV
    python juet_pdf_extract.py pdfs/ -o out/ --sources data/sources.csv --crosscheck

Outputs (in out/)
-----------------
    all_chunks.jsonl         <- PDF prose/table chunks + Odd/Even calendar record chunks
    all_tables.jsonl         <- PDF tables + Odd/Even calendar structured records
    review_queue.md          <- things a human must verify (conflicts, suspicious glyphs, total mismatches)
    summary.csv              <- one line per PDF (pages, tables, chunks, warnings)
    run_report.json          <- run-level success/failure report
    <doc_slug>/doc.md        <- clean markdown of the whole PDF (eyeball this)
    <doc_slug>/tables/*.csv  <- one CSV per table
    <doc_slug>/report.json   <- page-level quality metrics

What it fixes (found on the real JUET PDFs)
-------------------------------------------
 1. Table cells lost spaces and punctuation drifted to the end ("Prof VipinTyagi ."):
    cells are re-read from the page *by geometry* (clip=cell rect) so the text is exact.
 2. Rupee sign printed as "I" and commas displaced ("I103000 , ,"): repaired when the
    column/table is a money column; every repair goes to review_queue.md.
 3. Several rows merged into one cell ("14X??CIXXX | 14X??CIXXX"): split back into rows.
 4. Tables split across pages / repeated header rows: stitched into one table.
 5. Identical duplicate tables: de-duplicated. Same key with DIFFERENT values in two tables
    (e.g. Id-Ul-Fitr 9 vs 10 March): reported as a conflict, never silently picked.
 6. Footnote rows inside tables ("***Total fee includes ..."): moved out of the data rows.
 7. Repeated page headers/footers removed; heading hierarchy detected from font size/bold.
 8. 'Total' rows are checked arithmetically against the rows above them.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, re, statistics, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # pragma: no cover
    import fitz

try:
    import pdfplumber  # optional
except ImportError:  # pragma: no cover
    pdfplumber = None

# ----------------------------------------------------------------------------- config
MAX_CHARS = 1500          # prose chunk size (chars). ~375 tokens
OVERLAP_CHARS = 150       # overlap between prose chunks of the same section
TABLE_ROWS_PER_CHUNK = 25  # long tables are split in row groups (header repeated)
ROW_SENTENCE_MAX_ROWS = 80  # tables up to this many rows also get one sentence per row
MARGIN_FRAC = 0.07        # top/bottom page fraction searched for repeating header/footer
MONEY_HINT = re.compile(r"\b(inr|usd|fee|fees|charge|charges|amount|tuition|hostel|caution|total|price|rs\.?)\b", re.I)

BULLET_RE = re.compile(r"^\s*([\u2022\u25CF\u25AA\u25E6\-\u2013\*]|\(?[a-zA-Z]\)|\(?\d{1,2}\)|\d{1,2}\.)\s+")
HEADING_NUM_RE = re.compile(r"^\s*(\d{1,2}(\.\d{1,2}){0,3})[.)]?\s+\S")

# ----------------------------------------------------------------------------- helpers
def slugify(s: str) -> str:
    s = re.sub(r"\.pdf$", "", s, flags=re.I)
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:80] or "doc"


def norm_text(s: str) -> str:
    """Whitespace/typography cleanup that never changes meaning."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u00ad", "").replace("\u200b", "")
    s = re.sub(r"[ \t\u00a0]+", " ", s)
    s = re.sub(r"\s*\n\s*", "\n", s)
    s = re.sub(r"(?<=\w) +([\-\u2013]) +(?=\w)", r"\1", s)          # "Id -Ul -Fitr" -> "Id-Ul-Fitr"
    s = re.sub(r"(?<=\d) +([\u2013\-]) *(?=\d)", r"\1", s)           # "8 –13" -> "8–13"
    s = re.sub(r"(?<=\d)([\u2013\-]) +(?=\d)", r"\1", s)
    return s.strip()


def sha(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode("utf8")).hexdigest()[:12]


def md_escape(c: str) -> str:
    return (c or "").replace("|", "\\|").replace("\n", " ").strip()


def to_markdown(header: list[str], rows: list[list[str]]) -> str:
    """Render a rectangular Markdown table, including headerless/empty tables safely."""
    width = max(len(header), max((len(r) for r in rows), default=0), 1)
    if not header:
        header = [f"col{i+1}" for i in range(width)]
    else:
        header = list(header) + [f"col{i+1}" for i in range(len(header), width)]
    out = ["| " + " | ".join(md_escape(h) for h in header) + " |",
           "|" + "---|" * width]
    for row in rows:
        cells = list(row)[:width] + [""] * max(0, width - len(row))
        out.append("| " + " | ".join(md_escape(c) for c in cells) + " |")
    return "\n".join(out)


def indian_group(digits: str) -> str:
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    head = re.sub(r"(\d)(?=(\d{2})+$)", r"\1,", head)
    return f"{head},{tail}"


def parse_amount(s: str):
    m = re.search(r"(\d[\d,\s]*)(?:\.(\d+))?", s)
    if not m:
        return None
    try:
        return float(re.sub(r"[,\s]", "", m.group(1)) + ("." + m.group(2) if m.group(2) else ""))
    except ValueError:
        return None


# ----------------------------------------------------------------------------- page text by geometry
def clip_text(page, rect) -> str:
    """Text inside a rectangle, read from the page by geometry (keeps real spaces/punctuation)."""
    t = page.get_text("text", clip=fitz.Rect(rect), sort=True)
    return norm_text(t)


def glued_ratio(text: str) -> float:
    """Share of long tokens (>=22 chars without space, not URL/email). High => spaces were lost."""
    toks = [t for t in re.split(r"\s+", text) if t]
    if not toks:
        return 0.0
    bad = [t for t in toks if len(t) >= 22 and not re.search(r"[@/:_\\]|\d{6,}", t)]
    return len(bad) / len(toks)


# ----------------------------------------------------------------------------- table extraction
class Table:
    def __init__(self, page_no, bbox, header, rows, caption="", notes=None, section=""):
        self.page_start = self.page_end = page_no
        self.bbox = bbox
        self.header = header
        self.rows = rows
        self.caption = caption
        self.notes = notes or []
        self.section = section
        self.flags: list[str] = []
        self.id = ""

    @property
    def ncols(self):
        return len(self.header) if self.header else (max((len(r) for r in self.rows), default=0))


def split_multiline_rows(rows: list[list[str]]) -> list[list[str]]:
    """A cell block like 'A\\nB' | '4\\n4' | 'F\\nP' (all columns carry the same number of lines>1)
    is several rows merged by the PDF generator -> split into separate rows."""
    out = []
    for r in rows:
        parts = [(c or "").split("\n") for c in r]
        counts = {len(p) for p, c in zip(parts, r) if (c or "").strip()}
        n = max((len(p) for p in parts), default=1)
        nonempty = [p for p, c in zip(parts, r) if (c or "").strip()]
        # split only if >=2 non-empty cells and ALL non-empty cells have exactly the same line count
        if n > 1 and len(nonempty) >= 2 and len({len(p) for p in nonempty}) == 1 and all(len(p) == n for p in nonempty):
            for i in range(n):
                out.append([p[i].strip() if len(p) == n else "" for p in parts])
        else:
            out.append([(c or "").replace("\n", " ").strip() for c in r])
    return out


def extract_tables_on_page(page, page_no, headings_above):
    """Return [(bbox, grid)] for the page. Cells are read by geometry. Two tables that PyMuPDF fused because
    they almost touch are split again wherever consecutive rows have a vertical gap."""
    found = []
    # Different JUET PDFs use vector lines, faint borders, or whitespace-aligned columns.
    # Run all strategies and merge spatially identical detections so one strategy cannot
    # hide additional tables detected by another strategy.
    strategies = (
        ("lines_strict", {"snap_tolerance": 2, "join_tolerance": 1.5}),
        ("lines", {"snap_tolerance": 2, "join_tolerance": 1.5}),
        ("text", {"text_tolerance": 3, "intersection_tolerance": 5}),
    )
    detections = []
    for strategy, options in strategies:
        try:
            candidate = page.find_tables(strategy=strategy, **options)
            if candidate and candidate.tables:
                for table_obj in candidate.tables:
                    bbox = tuple(fitz.Rect(table_obj.bbox))
                    duplicate = False
                    for existing_bbox, _ in detections:
                        if all(abs(bbox[i] - existing_bbox[i]) < 3 for i in range(4)):
                            duplicate = True
                            break
                    if not duplicate:
                        detections.append((bbox, table_obj))
        except Exception:
            continue
    if not detections:
        return found
    for _, t in detections:
        blocks, cur = [], []
        prev_y1 = None
        for r in t.rows:
            rb = fitz.Rect(r.bbox)
            texts = [(clip_text(page, c) if c else "") for c in r.cells]
            empty_thin = not any(texts) and rb.height < 14        # spacer between two touching tables
            gap = prev_y1 is not None and rb.y0 - prev_y1 > 3.0
            if empty_thin or gap:
                if cur:
                    blocks.append(cur)
                cur = []
                prev_y1 = rb.y1
                if empty_thin:
                    continue
            cur.append((rb, texts))
            prev_y1 = rb.y1
        if cur:
            blocks.append(cur)
        for blk in blocks:
            grid = [texts for _, texts in blk]
            if not grid or all(not any(x for x in row) for row in grid):
                continue
            bb = blk[0][0]
            for rb, _ in blk[1:]:
                bb = bb | rb
            found.append((tuple(bb), grid))
    return found


def clean_grid(grid):
    """Split merged rows, pull out note/footnote rows, drop empty rows/columns. -> header, rows, notes"""
    # drop fully empty columns
    if not grid or not any(grid):
        return [], [], []
    ncol = max((len(r) for r in grid), default=0)
    if ncol == 0:
        return [], [], []
    grid = [r + [""] * (ncol - len(r)) for r in grid]
    keep = [j for j in range(ncol) if any((r[j] or "").strip() for r in grid)]
    grid = [[r[j] for j in keep] for r in grid]
    notes, body = [], []
    for r in grid:
        filled = [c for c in r if c.strip()]
        if not filled:
            continue
        # single-cell spanning row (footnote / 'Where' / long remark) in a multi-column table
        if len(r) >= 3 and len(filled) == 1 and r[0].strip() and (len(r[0]) > 40 or r[0].strip().lower() in ("where", "note", "notes")):
            notes.append(r[0].strip())
            continue
        body.append(r)
    if not body:
        return [], [], notes
    # header = first row if it looks like one (no digits-only cells, mostly non-numeric)
    first = body[0]
    def numeric(c): return bool(re.fullmatch(r"[\d.,%\s/:-]+", c.strip())) if c.strip() else False
    is_header = sum(1 for c in first if c.strip()) >= 2 and sum(numeric(c) for c in first) == 0
    header = [re.sub(r"\s+", " ", c.replace("\n", " ")).strip() for c in first] if is_header else []
    rows = body[1:] if is_header else body
    rows = split_multiline_rows(rows)
    return header, rows, notes


def stitch_tables(tables: list[Table]) -> list[Table]:
    """Join a table with its continuation on the next page. Requires: same width, next page, previous table
    ends near the page bottom, new table starts near the page top, and the new table either repeats the same
    header or has no header. A table with a DIFFERENT header is a new table."""
    out: list[Table] = []
    for t in tables:
        if out:
            p = out[-1]
            same_w = p.ncols == t.ncols and p.ncols > 0
            consecutive = t.page_start == p.page_end + 1
            at_top = t.bbox[1] < 120
            reaches_bottom = "reaches_bottom" in p.flags
            same_header = bool(p.header) and p.header == t.header
            if same_w and consecutive and at_top and reaches_bottom and (same_header or not t.header):
                p.rows.extend(t.rows)
                p.notes.extend(t.notes)
                p.page_end = t.page_end
                p.bbox, p.flags = t.bbox, list(t.flags)        # chain: next page may continue again
                continue
        out.append(t)
    return out


# ----------------------------------------------------------------------------- money repair
# Helvetica/WinAnsi PDFs have no rupee glyph; the generator wrote it as a symbol that extracts as the letter "I"
# ("I1,03,000").  This was reproduced on a test PDF.  Repair only when 'I' is directly followed by a money-like number.
RUPEE_I = re.compile(r"(?<![A-Za-z0-9\u20b9])I(?=\d[\d,]{2,}(?![\d]*[A-Za-z]))")


def rupee_fix_text(s: str) -> tuple[str, int]:
    return RUPEE_I.subn("\u20b9", s)


# ----------------------------------------------------------------------------- total check
def check_totals(t: Table, report: list):
    if not t.rows or t.ncols < 2:
        return
    for ri, r in enumerate(t.rows):
        if r and r[0].strip().lower().startswith("total"):
            for ci in range(len(r)):
                tot = parse_amount(r[ci]) if ci > 0 or re.search(r"\d", r[0]) else None
                if ci == 0:
                    m = re.search(r"(\d[\d,]*)\s*$", r[0])
                    tot = float(m.group(1).replace(",", "")) if m else None
                if tot is None:
                    continue
                col = []
                for rr in t.rows[:ri]:
                    if ci < len(rr):
                        v = parse_amount(rr[ci]) if re.fullmatch(r"\s*[\u20b9]?\s*[\d,.]+\s*", rr[ci] or "") else None
                        if v is not None:
                            col.append(v)
                if len(col) >= 2 and abs(sum(col) - tot) > 1e-6:
                    report.append(dict(kind="total_mismatch", page=t.page_start, table=t.id, column=ci,
                                       stated=tot, computed=sum(col), action="check the PDF / source: stated total != sum of rows"))


# ----------------------------------------------------------------------------- text blocks / structure
PAGE_NUM_RE = re.compile(r"^\(?\d{1,3}\)?$|^page\s*\d+(\s*of\s*\d+)?$", re.I)


def join_spans_with_geometry(spans: list[dict]) -> str:
    """Join PDF text spans while restoring spaces when their geometry indicates a gap."""
    kept = [s for s in spans if (s.get("text") or "").strip()]
    if not kept:
        return ""
    kept.sort(key=lambda s: (s["bbox"][0], s["bbox"][1]))
    out = (kept[0].get("text") or "").strip()
    prev = kept[0]
    for span in kept[1:]:
        current = (span.get("text") or "").strip()
        if not current:
            continue
        gap = float(span["bbox"][0]) - float(prev["bbox"][2])
        size = max(float(prev.get("size", 10)), float(span.get("size", 10)), 1.0)
        left = out[-1:] if out else ""
        right = current[:1]
        # Preserve explicit whitespace; otherwise infer a word boundary from the visual gap.
        if out and not out.endswith((" ", "\n", "\t")) and not current.startswith((" ", "\n", "\t")):
            if gap > max(0.8, size * 0.16) and (left.isalnum() or right.isalnum()):
                out += " "
        out += current
        prev = span
    return out.strip()


def page_rows(page, exclude_rects):
    """Visual text rows (outside tables), top-to-bottom. Pieces on the same baseline are joined left-to-right,
    so '1.1' + 'Sustained Disciplined Work' or '(a)' + 'Students must...' become ONE row."""
    d = page.get_text("dict", sort=True)
    pieces = []
    for b in d["blocks"]:
        if b.get("type") != 0:
            continue
        for l in b["lines"]:
            bbox = fitz.Rect(l["bbox"])
            if any(bbox.intersects(r) and (bbox & r).get_area() > 0.5 * bbox.get_area() for r in exclude_rects):
                continue
            spans = [s for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            txt = join_spans_with_geometry(l["spans"])
            pieces.append(dict(x0=bbox.x0, x1=bbox.x1, y0=bbox.y0, y1=bbox.y1, ymid=(bbox.y0 + bbox.y1) / 2, text=txt,
                               size=statistics.mean(s["size"] for s in spans),
                               bold=all(("bold" in s["font"].lower()) or (s["flags"] & 16) for s in spans),
                               fonts={s["font"] for s in spans}))
    pieces.sort(key=lambda p: (round(p["ymid"] / 2.5), p["x0"]))
    rows = []
    for p in pieces:
        if rows and abs(p["ymid"] - rows[-1]["ymid"]) <= max(2.5, 0.35 * p["size"]):
            r = rows[-1]
            gap = p["x0"] - r["x1"]
            r["text"] += ("  " if gap > 2.5 * p["size"] else " ") + p["text"]
            r["x1"], r["y0"], r["y1"] = max(r["x1"], p["x1"]), min(r["y0"], p["y0"]), max(r["y1"], p["y1"])
            r["size"] = max(r["size"], round(p["size"], 1))
            r["bold"] = r["bold"] and p["bold"]
            r["fonts"] |= p["fonts"]
            r["n"] += 1
        else:
            rows.append(dict(p, n=1))
    for r in rows:
        r["size"] = round(r["size"], 1)
        r["bbox"] = (r["x0"], r["y0"], r["x1"], r["y1"])
        r["y0"] = r["bbox"][1]
    return rows


def body_font_info(rows):
    sz, fn = Counter(), Counter()
    for r in rows:
        sz[r["size"]] += len(r["text"])
        for f in r["fonts"]:
            fn[f] += len(r["text"]) / max(1, len(r["fonts"]))
    body_size = sz.most_common(1)[0][0] if sz else 10.0
    body_font = fn.most_common(1)[0][0] if fn else ""
    return body_size, body_font


def is_formula_fragment(row, body_font) -> bool:
    """Equation pieces: short text set in a math/symbol font different from the body font."""
    fonts = {f.lower() for f in row["fonts"]}
    odd = any(("symbol" in f) or ("math" in f) or ("cambria" in f) for f in fonts) or \
          (body_font and not any(body_font.lower()[:6] in f for f in fonts) and any("timesnewroman" in f for f in fonts))
    return odd and len(row["text"]) <= 24


def find_repeating_margin_lines(doc, pages) -> set[str]:
    cnt = Counter()
    for pi in pages:
        pg = doc[pi]
        h = pg.rect.height
        seen = set()
        for ln in page_rows(pg, []):
            if ln["bbox"][3] < h * MARGIN_FRAC or ln["bbox"][1] > h * (1 - MARGIN_FRAC):
                seen.add(re.sub(r"\d+", "#", ln["text"].strip()))
        cnt.update(seen)
    thr = max(2, int(0.5 * len(pages)))
    return {k for k, v in cnt.items() if v >= thr} if len(pages) >= 3 else set()


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d[\d,./%]*\d|\d", text))


# ----------------------------------------------------------------------------- dual-part PDFs
SRC_MARK = re.compile(r"^\s*Source Page (\d+)\s*$", re.M)


def plan_pages(doc):
    """Some 'RAG-ready' PDFs = searchable text section (with 'Source Page N' markers) + the ORIGINAL pages appended.
    Using both would duplicate every fact, so use the original pages and keep the text section only for cross-checking."""
    texts = [p.get_text("text") for p in doc]
    marks = [(i, int(m.group(1))) for i, t in enumerate(texts) for m in SRC_MARK.finditer(t)]
    plan = dict(use=list(range(len(doc))), source_page={}, part_a_text={}, notes="", dual=False)
    if len(marks) < 3:
        return plan
    last_marked = max(i for i, _ in marks)
    K = max(n for _, n in marks)
    b_start = last_marked + 1
    if abs((len(doc) - b_start) - K) > 1 or b_start >= len(doc):
        return plan
    # verify: original page 1 should resemble source page 1 (word overlap)
    seg: dict[int, str] = {}
    full = "\n".join(texts[: b_start])
    parts = re.split(SRC_MARK, full)             # [pre, n1, text1, n2, text2, ...]
    plan["notes"] = norm_text(parts[0])
    for j in range(1, len(parts) - 1, 2):
        seg[int(parts[j])] = parts[j + 1]
    sims = []
    for n in range(1, min(K, 6) + 1):
        if n in seg and b_start + n - 1 < len(doc):
            a, b = set(re.findall(r"[a-z]{4,}", seg[n].lower())), set(re.findall(r"[a-z]{4,}", texts[b_start + n - 1].lower()))
            if a and b:
                sims.append(len(a & b) / len(a | b))
    if not sims or statistics.mean(sims) < 0.55:
        return plan
    plan.update(use=list(range(b_start, len(doc))), dual=True, part_a_text=seg,
                source_page={b_start + n - 1: n for n in range(1, K + 1)})
    return plan


# ----------------------------------------------------------------------------- doc metadata
def doc_metadata(path: Path, sources: dict) -> dict:
    name = path.stem
    low = name.lower()
    md = dict(doc=path.name, doc_slug=slugify(path.name), doc_type="general", year=None, session=None, audience="students")
    ym = re.search(r"(20\d\d)[-_](\d\d)", name) or re.search(r"(20\d\d)", name)
    if ym:
        md["year"] = ym.group(0).replace("_", "-")
    if "calendar" in low:
        md["doc_type"] = "academic_calendar"
        md["session"] = "even" if "even" in low else "odd" if "odd" in low else None
    elif "fee" in low:
        md["doc_type"] = "fee_structure"
    elif "standing" in low or "order" in low or "rules" in low:
        md["doc_type"] = "rules_regulations"
    elif "librar" in low or "lrc" in low:
        md["doc_type"] = "library"
    elif "department" in low:
        md["doc_type"] = "department_info"
    elif "placement" in low or "brochure" in low:
        md["doc_type"] = "placement_brochure"
        md["audience"] = "recruiters"
    row = sources.get(path.name) or sources.get(path.stem)
    if row:
        md.update({k: v for k, v in row.items() if v})
    return md


def load_sources(p: str | None) -> dict:
    if not p:
        return {}
    source_path = Path(p)
    if not source_path.is_file():
        raise FileNotFoundError(f"Sources CSV not found: {source_path}")
    out = {}
    with open(source_path, newline="", encoding="utf8-sig") as f:
        for r in csv.DictReader(f):
            out[r.get("file") or ""] = {k: v for k, v in r.items() if k != "file"}
    return out


def crosscheck_pdfplumber(path: Path, used_pages: list[int]) -> dict:
    """Compare per-page table counts with pdfplumber when installed; diagnostic only."""
    result = {"available": pdfplumber is not None, "pages_checked": 0, "table_counts": {}, "errors": []}
    if pdfplumber is None:
        result["errors"].append("pdfplumber is not installed")
        return result
    try:
        with pdfplumber.open(str(path)) as pdf:
            for page_no in used_pages:
                idx = page_no - 1
                if idx < 0 or idx >= len(pdf.pages):
                    continue
                try:
                    tables = pdf.pages[idx].extract_tables() or []
                    result["table_counts"][str(page_no)] = len(tables)
                    result["pages_checked"] += 1
                except Exception as exc:
                    result["errors"].append(f"page {page_no}: {type(exc).__name__}: {exc}")
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result


# ----------------------------------------------------------------------------- main per-PDF extraction
OVERRIDES: dict = {}
GUIDANCE_SEC = re.compile(r"retrieval guidance|metadata and retrieval|document metadata|rag retrieval", re.I)
KV_LINE = re.compile(r"^[A-Z][A-Za-z /&()'-]{2,34}:\s+\S")
CLEAN_HDR_DUP = re.compile(r"\b(\w+)( \1\b)+")


def save_review_image(doc, pno, outdir, slug) -> str:
    p = outdir / "review_images" / f"{slug}_p{pno}.png"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        doc[pno - 1].get_pixmap(dpi=110).save(str(p))
    return str(p.relative_to(outdir))


def extract_pdf(path: Path, outdir: Path, sources: dict, args) -> dict:
    doc = fitz.open(path)
    meta = doc_metadata(path, sources)
    slug = meta["doc_slug"]
    ddir = outdir / slug
    (ddir / "tables").mkdir(parents=True, exist_ok=True)
    review: list[dict] = []
    plan = plan_pages(doc)
    use = plan["use"]
    if plan["dual"]:
        review.append(dict(kind="dual_part_pdf", action=f"PDF = searchable-text part + original pages; used original pages {use[0]+1}-{use[-1]+1} only, "
                                                        f"text part used for number cross-check"))
    # document-level notes (version warning etc.) found in the preamble / first page
    first_txt = doc[0].get_text("text")
    ay = re.search(r"A\.?Y\.?\s*(20\d\d\s*[-\u2013]\s*\d\d(?:\d\d)?)", first_txt + " " + plan["notes"])
    if ay:
        meta["academic_year"] = re.sub(r"\s", "", ay.group(1))
    vn = re.search(r"(Important version note:.*?)(?:\n\n|$)", plan["notes"], re.S | re.I)
    if vn:
        meta["version_note"] = norm_text(vn.group(1).replace("\n", " "))
    margin_set = find_repeating_margin_lines(doc, use)

    elements: list[dict] = []
    all_tables: list[Table] = []
    page_reports = []
    section_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    buf_page = [None]

    def section_path() -> str:
        return " > ".join(t for _, t in section_stack)

    def flush_para():
        if buf:
            text = norm_text(" ".join(buf))
            if text:
                elements.append(dict(type="paragraph", page=buf_page[0], text=text, section=section_path()))
        buf.clear()
        buf_page[0] = None

    for pi in use:
        page = doc[pi]
        pno = pi + 1
        raw_tabs = extract_tables_on_page(page, pno, section_path())
        rects = [fitz.Rect(b) for b, _ in raw_tabs]
        rows = page_rows(page, rects)
        body_size, body_font = body_font_info(rows)
        items = []
        for bbox, grid in raw_tabs:
            header, trows, notes = clean_grid(grid)
            if not trows and not header:
                continue
            header = [CLEAN_HDR_DUP.sub(r"\1", h) for h in header]
            t = Table(pno, bbox, header, trows, notes=notes)
            if bbox[3] > page.rect.height - 140:
                t.flags.append("reaches_bottom")
            items.append((bbox[1], "table", t))
        # formula fragments -> one marker row
        prev_formula = False
        for r in rows:
            key = re.sub(r"\d+", "#", r["text"].strip())
            in_margin = r["bbox"][3] < page.rect.height * MARGIN_FRAC or r["bbox"][1] > page.rect.height * (1 - MARGIN_FRAC)
            if in_margin and (key in margin_set or PAGE_NUM_RE.match(r["text"].strip())):
                continue
            if PAGE_NUM_RE.match(r["text"].strip()) and len(r["text"].strip()) <= 5 and (in_margin or r["y0"] < 90):
                continue
            if is_formula_fragment(r, body_font):
                if not prev_formula:
                    items.append((r["y0"], "formula", r))
                prev_formula = True
                continue
            prev_formula = False
            items.append((r["y0"], "line", r))
        items.sort(key=lambda x: (round(x[0], 1), 0 if x[1] == "table" else 1))
        last = None
        for y, kind, payload in items:
            if kind == "table":
                flush_para()
                t: Table = payload
                prev = elements[-1] if elements else None
                if prev and prev["type"] == "paragraph" and len(prev["text"]) < 200 and prev["page"] == pno and prev["text"].rstrip().endswith(":"):
                    t.caption = prev["text"]
                t.section = section_path()
                elements.append(dict(type="table_ref", page=pno, table=t, section=section_path()))
                all_tables.append(t)
                last = None
                continue
            if kind == "formula":
                flush_para()
                img = save_review_image(doc, pno, outdir, slug)
                elements.append(dict(type="paragraph", page=pno, section=section_path(),
                                     text="[Formula/equation here - see the original page image; the words that follow explain its symbols.]"))
                if not any(x['kind'] == 'formula_on_page' and x['page'] == pno for x in review):
                    review.append(dict(kind="formula_on_page", page=pno, image=img, action="equation text is not machine-readable; type the formula by hand into the chunk or keep the page image for a vision model"))
                last = None
                continue
            ln = payload
            text = ln["text"].strip()
            numbered = HEADING_NUM_RE.match(text)
            short = len(text) < 120 and not text.endswith((".", ",", ";", ":-"))
            big = ln["size"] >= body_size * 1.15
            is_head = short and not KV_LINE.match(text) and (
                (ln["bold"] and ln["size"] >= body_size * 0.95 and not re.fullmatch(r"[\W\d_]+", text)) or big)
            if re.fullmatch(r"\(?[a-zA-Z0-9]{1,4}\)\.?|\*", text) or re.match(r"^\s*([\u2022\-\*\u2013]|\(?[a-zA-Z]\)|\(\d{1,2}\))\s", text):
                is_head = False
            if is_head:
                flush_para()
                level = 1 if ln["size"] >= body_size * 1.5 else 2 if (big or text.isupper()) else 3
                if numbered:
                    level = min(1 + numbered.group(1).count("."), 4)
                if elements and elements[-1]["type"] == "heading" and elements[-1]["page"] == pno and elements[-1].get("size") == ln["size"] \
                        and abs(ln["bbox"][1] - elements[-1]["y1"]) < ln["size"] * 1.5 and not numbered and not text[:1].isdigit():
                    elements[-1]["text"] += " " + text
                    elements[-1]["y1"] = ln["bbox"][3]
                    section_stack[-1] = (section_stack[-1][0], elements[-1]["text"])
                else:
                    while section_stack and section_stack[-1][0] >= level:
                        section_stack.pop()
                    section_stack.append((level, text))
                    elements.append(dict(type="heading", page=pno, level=level, text=text, size=ln["size"], y1=ln["bbox"][3], section=section_path()))
                last = ln
                continue
            if BULLET_RE.match(text) or KV_LINE.match(text):
                flush_para()
            elif last is not None and ln["bbox"][1] - last["bbox"][3] > ln["size"] * 1.15:
                flush_para()
            if not buf:
                buf_page[0] = pno
            if buf and buf[-1].endswith("-") and not buf[-1].endswith(" -") and text[:1].islower():
                buf[-1] = buf[-1][:-1] + text
            else:
                buf.append(text)
            last = ln
        # a paragraph may continue on the next page unless it ended a sentence
        if buf and buf[-1].rstrip().endswith((".", "!", "?", ":", ";")):
            flush_para()
        naive_all = page.get_text("text")
        page_text = " ".join(e["text"] for e in elements if e.get("page") == pno and e["type"] == "paragraph")
        page_reports.append(dict(page=pno, source_page=plan["source_page"].get(pi), chars=len(naive_all), tables=len(raw_tabs),
                                 glued_ratio=round(glued_ratio(page_text), 4), glued_ratio_naive_table_cells=None,
                                 needs_ocr=len(naive_all.strip()) < 40 and bool(page.get_images())))
        if len(naive_all.strip()) < 40 and page.get_images():
            review.append(dict(kind="needs_ocr", page=pno, image=save_review_image(doc, pno, outdir, slug),
                               action="page has images but no text layer; run OCR / vision model on this page"))
        # cross-check numbers against the searchable-text twin of this page
        sp = plan["source_page"].get(pi)
        if sp and sp in plan["part_a_text"]:
            a = numbers_in(plan["part_a_text"][sp])
            b = numbers_in(naive_all)
            only_a, only_b = sorted(a - b)[:8], sorted(b - a)[:8]
            if len(a - b) > 3 or len(b - a) > 6:
                review.append(dict(kind="twin_page_number_mismatch", page=pno, source_page=sp, only_in_text_part=only_a, only_in_original=only_b,
                                   image=save_review_image(doc, pno, outdir, slug),
                                   action="numbers differ between the two copies of this page; check the page image"))
    flush_para()

    # -- stitch + dedupe tables
    all_tables = stitch_tables(all_tables)
    surviving = {id(t) for t in all_tables}
    elements = [e for e in elements if e["type"] != "table_ref" or id(e["table"]) in surviving]
    seen_sig: dict[str, Table] = {}
    uniq: list[Table] = []
    for t in all_tables:
        sig = json.dumps([t.header, t.rows], ensure_ascii=False)
        if sig in seen_sig:
            review.append(dict(kind="duplicate_table_removed", page=t.page_start, same_as_page=seen_sig[sig].page_start,
                               action="identical table appeared twice in the PDF; kept one"))
            elements = [e for e in elements if not (e["type"] == "table_ref" and e["table"] is t)]
            continue
        seen_sig[sig] = t
        uniq.append(t)
    all_tables = uniq
    for i, t in enumerate(all_tables, 1):
        t.id = f"{slug}_t{i:02d}"
        check_totals(t, review)
        ov = OVERRIDES.get(t.id, {})
        if ov.get("header"):
            t.header = ov["header"]
        if ov.get("caption"):
            t.caption = ov["caption"]
        if t.header and (any(not h.strip() for h in t.header) or any(re.search(r"\(\d\)", h) for h in t.header)) and not ov.get("header"):
            review.append(dict(kind="header_unclear", page=t.page_start, table=t.id,
                               action="header cell is empty/merged; fix with overrides.json -> {\"" + t.id + "\": {\"header\": [...]}}"))
        if not t.header and t.ncols >= 2 and len(t.rows) >= 2:
            review.append(dict(kind="headerless_table", page=t.page_start, table=t.id, action="no header row found; columns are named col1..; add a caption if needed"))

    # -- rupee glyph repair (only in docs that talk about money)
    money_doc = meta["doc_type"] == "fee_structure" or any(re.search(r"\bINR\b|\u20b9|\bfee", e["text"], re.I) for e in elements if e["type"] == "paragraph")
    if money_doc:
        fixed_pages = Counter()
        for e in elements:
            if e["type"] == "paragraph":
                e["text"], n = rupee_fix_text(e["text"])
                fixed_pages[e["page"]] += n
        for t in all_tables:
            t.header = [rupee_fix_text(h)[0] for h in t.header]
            t.notes = [rupee_fix_text(n)[0] for n in t.notes]
            for r in t.rows:
                for ci, c in enumerate(r):
                    r[ci], n = rupee_fix_text(c)
                    fixed_pages[t.page_start] += n
        for pg_, n in sorted(fixed_pages.items()):
            if n:
                review.append(dict(kind="rupee_glyph_repair", page=pg_, count=n, image=save_review_image(doc, pg_, outdir, slug),
                                   action="the PDF's rupee sign extracts as the letter 'I'; replaced with the rupee sign. Confirm on the page image"))
    for r in review:
        if r["kind"] in ("rupee_glyph_repair", "total_mismatch") and "image" not in r:
            r["image"] = save_review_image(doc, r["page"], outdir, slug)

    # -- conflicts: same key, different values, tables with the same header
    by_hdr: dict[tuple, list[Table]] = defaultdict(list)
    for t in all_tables:
        if t.header and t.ncols >= 2:
            by_hdr[tuple(h.lower() for h in t.header)].append(t)
    for hdr, ts in by_hdr.items():
        if len(ts) < 2:
            continue
        seen: dict[str, tuple] = {}
        for t in ts:
            for r in t.rows:
                key = r[0].strip().lower()
                val = tuple(c.strip() for c in r[1:])
                if not key:
                    continue
                if key in seen and seen[key][0] != val:
                    review.append(dict(kind="conflicting_values", key=r[0], value_a=" | ".join(seen[key][0]), page_a=seen[key][1],
                                       value_b=" | ".join(val), page_b=t.page_start, image=save_review_image(doc, t.page_start, outdir, slug),
                                       action="same row appears twice with different values -> check the official source and delete one"))
                seen.setdefault(key, (val, t.page_start))

    # -- write tables
    table_records = []
    eval_seeds = []
    for t in all_tables:
        with open(ddir / "tables" / f"{t.id}.csv", "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            if t.header:
                w.writerow(t.header)
            w.writerows(t.rows)
        hdr = [h if h.strip() else f"col{i+1}" for i, h in enumerate(t.header)] if t.header else [f"col{i+1}" for i in range(t.ncols)]
        recs = [{hdr[i] if i < len(hdr) else f"col{i+1}": c for i, c in enumerate(r)} for r in t.rows]
        table_records.append(dict(table_id=t.id, doc=meta["doc"], pages=[t.page_start, t.page_end], section=t.section, caption=t.caption,
                                  header=hdr, notes=t.notes, records=recs, **{k: meta[k] for k in ("doc_type", "year", "session")}))
        if t.header and re.search(r"question", t.header[0], re.I):
            for r in t.rows:
                eval_seeds.append(dict(doc=meta["doc"], question=r[0], expected_section=r[1] if len(r) > 1 else "", guidance=r[2] if len(r) > 2 else ""))

    # -- markdown + chunks
    md_lines = [f"# {meta['doc']}", ""]
    if meta.get("version_note"):
        md_lines += [f"> {meta['version_note']}", ""]
    chunks = []
    sec_prose: dict[str, list[tuple[int, str]]] = defaultdict(list)

    def ctx_prefix(section: str) -> str:
        return f"[{path.stem.replace('_', ' ')}" + (f" > {section}" if section else "") + "]"

    base_meta = {k: v for k, v in meta.items() if k not in ("doc_slug",)}

    def add_chunk(text, section, pages, ctype, extra=None):
        guidance = bool(GUIDANCE_SEC.search(section or ""))
        md = dict(base_meta, section=section, page_start=pages[0], page_end=pages[-1], content_type="doc_guidance" if guidance else ctype,
                  index=not guidance, **(extra or {}))
        sps = [plan["source_page"].get(p - 1) for p in pages if plan["source_page"].get(p - 1)]
        if sps:
            md["source_page"] = sps[0] if len(set(sps)) == 1 else f"{sps[0]}-{sps[-1]}"
        chunks.append(dict(id=sha(meta["doc"], pages, ctype, text[:80], len(chunks)), text=f"{ctx_prefix(section)}\n{text}".strip(), metadata=md))

    def flush_prose(section):
        items = sec_prose.pop(section, [])
        if not items:
            return
        cur, pages = "", []
        for pg, txt in items:
            for unit in (re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\u20b9])", txt) if len(txt) > MAX_CHARS else [txt]):
                if len(cur) + len(unit) + 1 > MAX_CHARS and cur:
                    add_chunk(cur.strip(), section, pages or [pg], "prose")
                    tail = cur[-OVERLAP_CHARS:]
                    cur, pages = ((tail[tail.find(" ") + 1:] + "\n") if OVERLAP_CHARS else ""), []
                cur += unit + "\n"
                pages.append(pg)
        if cur.strip():
            add_chunk(cur.strip(), section, pages or [items[0][0]], "prose")

    cur_section = ""
    for e in elements:
        if e["type"] == "heading":
            flush_prose(cur_section)
            cur_section = e["section"]
            md_lines += [("#" * (min(e["level"], 5) + 1)) + " " + e["text"], ""]
        elif e["type"] == "paragraph":
            if e["section"] != cur_section:
                flush_prose(cur_section)
                cur_section = e["section"]
            sec_prose[cur_section].append((e["page"], e["text"]))
            md_lines += [e["text"], ""]
        elif e["type"] == "table_ref":
            t: Table = e["table"]
            flush_prose(cur_section)
            hdr = [h if h.strip() else f"col{i+1}" for i, h in enumerate(t.header)] if t.header else [f"col{i+1}" for i in range(t.ncols)]
            md_lines += ([f"**{t.caption}**", ""] if t.caption else []) + [to_markdown(hdr, t.rows), ""]
            md_lines += [f"> Note: {n}" for n in t.notes] + ([""] if t.notes else [])
            sec, pages = t.section, [t.page_start, t.page_end]
            extra = dict(table_id=t.id)
            small = len(t.rows) <= TABLE_ROWS_PER_CHUNK and sum(len(c) for r in t.rows for c in r) < MAX_CHARS * 1.5
            if small:
                add_chunk((f"{t.caption}\n" if t.caption else "") + to_markdown(hdr, t.rows) + "".join(f"\nNote: {n}" for n in t.notes), sec, pages, "table", extra)
            else:
                for i in range(0, len(t.rows), TABLE_ROWS_PER_CHUNK):
                    part = t.rows[i:i + TABLE_ROWS_PER_CHUNK]
                    add_chunk((f"{t.caption}\n" if t.caption else "") + f"(rows {i+1}-{i+len(part)} of {len(t.rows)})\n" + to_markdown(hdr, part), sec, pages, "table_part", extra)
            if 2 <= t.ncols <= 8 and len(t.rows) <= ROW_SENTENCE_MAX_ROWS:
                for r in t.rows:
                    pairs = [f"{h}: {c}" for h, c in zip(hdr, r) if c.strip()] if t.header else [c for c in r if c.strip()]
                    if len(pairs) >= 2:
                        add_chunk(("; ".join(pairs) if t.header else " | ".join(pairs)) + ".", sec, pages, "table_row", extra)
            for n in t.notes:
                add_chunk(f"Note for table '{t.caption or t.section}': {n}", sec, pages, "table_note", extra)
    flush_prose(cur_section)
    for s in list(sec_prose):
        flush_prose(s)
    if plan["notes"] and plan["dual"]:
        add_chunk(plan["notes"], "Document notes", [1, 1], "doc_note")
        chunks[-1]["metadata"]["index"] = False

    (ddir / "doc.md").write_text("\n".join(md_lines), encoding="utf8")
    (ddir / "report.json").write_text(json.dumps(dict(meta=meta, pages=page_reports, review=review), ensure_ascii=False, indent=1), encoding="utf8")
    crosscheck = crosscheck_pdfplumber(path, [pi + 1 for pi in use]) if getattr(args, "crosscheck", False) else None
    if crosscheck and crosscheck.get("errors"):
        review.append(dict(kind="pdfplumber_crosscheck_warning", details=crosscheck["errors"],
                           action="diagnostic only; install/update pdfplumber or inspect the affected pages"))
    if crosscheck and crosscheck.get("available"):
        for pr in page_reports:
            count = crosscheck["table_counts"].get(str(pr["page"]))
            if count is not None:
                pr["pdfplumber_tables"] = count
                pr["pymupdf_tables"] = pr["tables"]
                pr["table_count_delta"] = pr["tables"] - count

    # Keep document handles short-lived; the caller receives only plain Python data.
    doc.close()
    return dict(meta=meta, chunks=chunks, tables=table_records, review=review, pages=len(use),
                page_reports=page_reports, eval_seeds=eval_seeds, crosscheck=crosscheck)


# ----------------------------------------------------------------------------- structured Odd/Even semester calendar data
CALENDAR_FOLDERS = {
    "odd_semester_2026": ("odd", "2026-2027"),
    "even_semester_2027": ("even", "2026-2027"),
}
CALENDAR_CATEGORIES = ("academic_schedule", "holidays", "vacations")


def _read_calendar_json(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required calendar JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ValueError(f"Expected a JSON array of objects: {path}")
    return data


def _read_calendar_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required calendar CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _normal_calendar_row(row: dict) -> dict:
    return {str(k): "" if v is None else str(v).strip() for k, v in row.items()}


def _calendar_record_text(row: dict, category: str, semester: str, academic_year: str) -> str:
    prefix = [
        "JUET Academic Calendar",
        f"Academic year: {academic_year}",
        f"Semester: {semester}",
    ]
    if category == "academic_schedule":
        fields = [
            "Record type: Academic schedule",
            f"Event: {row.get('event', '')}",
            f"Date or schedule: {row.get('date_or_schedule', '')}",
            f"Audience: {row.get('audience', 'Not specified')}",
        ]
    elif category == "holidays":
        fields = [
            "Record type: Holiday",
            f"Holiday: {row.get('holiday', '')}",
            f"Date or notes: {row.get('date_or_notes', '')}",
            f"Audience: {row.get('audience', 'Not specified')}",
        ]
    else:
        fields = [
            "Record type: Vacation",
            f"Vacation: {row.get('vacation', '')}",
            f"From: {row.get('from_date', '')}",
            f"To: {row.get('to_date', '')}",
            f"Audience: {row.get('audience', 'Not specified')}",
        ]
    if row.get("notes"):
        fields.append(f"Source note: {row['notes']}")
    return "\n".join(prefix + fields)


def load_calendar_data(inputs: list[str]) -> tuple[list[dict], list[dict], list[dict]]:
    """Read both semester folders; JSON is canonical, CSV is cross-validated, never double-indexed."""
    roots = [Path(x).expanduser().resolve() for x in inputs]
    folders = {}
    for root in roots:
        if root.is_dir():
            for folder_name in CALENDAR_FOLDERS:
                candidate = root / folder_name
                if candidate.is_dir():
                    folders[folder_name] = candidate
            # Also allow passing data/raw itself or a parent directory.
            for candidate in root.rglob("*"):
                if candidate.is_dir() and candidate.name in CALENDAR_FOLDERS:
                    folders[candidate.name] = candidate

    calendar_chunks, calendar_tables, validation = [], [], []
    for folder_name, (semester, academic_year) in CALENDAR_FOLDERS.items():
        folder = folders.get(folder_name)
        if folder is None:
            continue
        for category in CALENDAR_CATEGORIES:
            json_path = folder / f"{category}.json"
            csv_path = folder / f"{category}.csv"
            json_rows = _read_calendar_json(json_path)
            csv_rows = _read_calendar_csv(csv_path)
            json_norm = [_normal_calendar_row(x) for x in json_rows]
            csv_norm = [_normal_calendar_row(x) for x in csv_rows]
            mismatch = [
                i for i, (a, b) in enumerate(zip(json_norm, csv_norm), start=1)
                if a != b
            ]
            matches = len(json_norm) == len(csv_norm) and not mismatch
            validation.append({
                "folder": folder_name,
                "category": category,
                "json_file": json_path.name,
                "csv_file": csv_path.name,
                "json_records": len(json_rows),
                "csv_records": len(csv_rows),
                "content_matches": matches,
                "mismatched_rows": mismatch,
                "chunk_source": "JSON only (CSV validated to avoid duplicate chunks)",
            })

            # Store one structured table object per source category file.
            table_rows = []
            for row in json_rows:
                event_name = (
                    row.get("event") if category == "academic_schedule"
                    else row.get("holiday") if category == "holidays"
                    else row.get("vacation")
                )
                if category == "academic_schedule":
                    date_text = row.get("date_or_schedule", "")
                elif category == "holidays":
                    date_text = row.get("date_or_notes", "")
                else:
                    date_text = f"{row.get('from_date', '')} to {row.get('to_date', '')}"
                text = _calendar_record_text(row, category, semester, academic_year)
                event_id = str(row.get("event_id") or sha(folder_name, category, event_name, date_text))
                metadata = {
                    "doc": json_path.name,
                    "source": str(json_path),
                    "doc_type": "academic_calendar",
                    "academic_year": academic_year,
                    "semester": semester,
                    "calendar_category": category,
                    "event": str(event_name or ""),
                    "date_text": str(date_text),
                    "audience": str(row.get("audience", "Not specified")),
                    "event_id": event_id,
                    "content_type": "calendar_record",
                    "index": True,
                }
                calendar_chunks.append({
                    "id": f"calendar_{semester}_{event_id}",
                    "text": text,
                    "metadata": metadata,
                })
                table_rows.append(row)

            calendar_tables.append({
                "table_id": f"calendar_{semester}_{category}",
                "doc": json_path.name,
                "source": str(json_path),
                "pages": [],
                "section": f"{semester.title()} semester {category}",
                "caption": f"JUET {semester} semester {category.replace('_', ' ')}",
                "header": list(json_rows[0].keys()) if json_rows else [],
                "notes": [],
                "records": table_rows,
                "doc_type": "academic_calendar",
                "academic_year": academic_year,
                "semester": semester,
                "calendar_category": category,
            })

    return calendar_chunks, calendar_tables, validation


# ----------------------------------------------------------------------------- CLI
def discover_pdfs(inputs: list[str]) -> list[Path]:
    """Resolve files/folders, recursively discover PDFs, and de-duplicate paths."""
    found: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if not path.exists():
            print(f"[!] Input does not exist: {path}", file=sys.stderr)
            continue
        if path.is_file():
            if path.suffix.lower() == ".pdf":
                found.append(path.resolve())
            else:
                print(f"[!] Skipping non-PDF file: {path}", file=sys.stderr)
        elif path.is_dir():
            found.extend(p.resolve() for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    unique = {str(p): p for p in found}
    return sorted(unique.values(), key=lambda p: str(p).lower())


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write UTF-8 JSONL atomically to avoid half-written output files."""
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="PDF files or folders (folders are searched recursively)")
    ap.add_argument("-o", "--out", default="out", help="output directory")
    ap.add_argument("--sources", help="optional sources.csv (columns: file,source_url,downloaded_on,...)")
    ap.add_argument("--overrides", help="optional overrides.json: {table_id: {header: [...], caption: \"...\"}}")
    ap.add_argument("--crosscheck", action="store_true", help="compare per-page table counts with pdfplumber")
    ap.add_argument("--strict", action="store_true", help="return a non-zero exit code if any PDF fails")
    args = ap.parse_args()

    try:
        pdfs = discover_pdfs(args.inputs)
        calendar_chunks, calendar_tables, calendar_validation = load_calendar_data(args.inputs)
        if not pdfs and not calendar_chunks:
            ap.error("No PDFs or supported Odd/Even semester calendar data found in the supplied input paths.")
        outdir = Path(args.out).expanduser().resolve()
        if any(outdir == pdf or outdir in pdf.parents for pdf in pdfs):
            ap.error("Output directory cannot be a PDF file or a parent folder containing an input PDF.")
        outdir.mkdir(parents=True, exist_ok=True)
        sources = load_sources(args.sources)
        if args.overrides:
            override_path = Path(args.overrides)
            if not override_path.is_file():
                ap.error(f"Overrides JSON not found: {override_path}")
            loaded = json.loads(override_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                ap.error("Overrides JSON must contain an object keyed by table_id.")
            OVERRIDES.update(loaded)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"[ERROR] Setup failed: {exc}", file=sys.stderr)
        return 2

    all_chunks, all_tables, all_seeds = [], [], []
    review_md = ["# Review queue (verify these before trusting the bot)\n"]
    summary, failures = [], []
    for pdf_path in pdfs:
        print(f"[+] {pdf_path.name}")
        try:
            result = extract_pdf(pdf_path, outdir, sources, args)
            all_chunks.extend(result["chunks"])
            all_tables.extend(result["tables"])
            all_seeds.extend(result["eval_seeds"])
            kinds = Counter(item["kind"] for item in result["review"])
            glued = [page["glued_ratio"] for page in result["page_reports"]]
            row = dict(
                doc=pdf_path.name, pages=result["pages"], chunks=len(result["chunks"]),
                tables=len(result["tables"]), review_items=len(result["review"]),
                max_glued_ratio=max(glued) if glued else 0,
                indexed_chunks=sum(1 for chunk in result["chunks"] if chunk["metadata"].get("index")),
                status="ok", **dict(kinds),
            )
            if result.get("crosscheck"):
                row["pdfplumber_pages_checked"] = result["crosscheck"]["pages_checked"]
            summary.append(row)
            if result["review"]:
                review_md.append(f"\n## {pdf_path.name}\n")
                for item in result["review"]:
                    details = "; ".join(f"{key}={value}" for key, value in item.items() if key != "kind")
                    review_md.append(f"- **{item['kind']}** {details}")
        except Exception as exc:
            failures.append((pdf_path, exc))
            summary.append(dict(doc=pdf_path.name, pages=0, chunks=0, tables=0,
                                review_items=1, max_glued_ratio=0, indexed_chunks=0,
                                status=f"failed: {type(exc).__name__}: {exc}"))
            review_md.extend([f"\n## {pdf_path.name}\n",
                              f"- **pdf_processing_error** {type(exc).__name__}: {exc}"])
            print(f"[ERROR] {pdf_path.name}: {type(exc).__name__}: {exc}", file=sys.stderr)

    # Add structured Odd/Even calendar records to the same all_chunks.jsonl.
    all_chunks.extend(calendar_chunks)
    # Keep calendar source tables in the same all_tables.jsonl as extracted PDF tables.
    all_tables.extend(calendar_tables)
    if calendar_validation:
        (outdir / "calendar_validation.json").write_text(
            json.dumps(calendar_validation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for item in calendar_validation:
            if not item["content_matches"]:
                review_md.append(
                    f"- **calendar_csv_json_mismatch** {item['folder']}/{item['category']}: "
                    f"JSON={item['json_records']}, CSV={item['csv_records']}, "
                    f"mismatched rows={item['mismatched_rows']}"
                )

    seen_ids = set()
    for chunk in all_chunks:
        original_id = chunk["id"]
        suffix = 1
        while chunk["id"] in seen_ids:
            suffix += 1
            chunk["id"] = f"{original_id}_{suffix}"
        seen_ids.add(chunk["id"])

    write_jsonl(outdir / "all_chunks.jsonl", all_chunks)
    write_jsonl(outdir / "all_tables.jsonl", all_tables)
    write_jsonl(outdir / "eval_seeds.jsonl", all_seeds)
    (outdir / "review_queue.md").write_text("\n".join(review_md), encoding="utf-8")

    keys = sorted({key for row in summary for key in row})
    with (outdir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary)

    run_report = {
        "input_pdfs": len(pdfs),
        "calendar_chunks": len(calendar_chunks),
        "calendar_tables": len(calendar_tables),
        "calendar_validation_files": len(calendar_validation),
        "successful_pdfs": len(pdfs) - len(failures),
        "failed_pdfs": [{"file": str(path), "error": f"{type(exc).__name__}: {exc}"} for path, exc in failures],
        "chunks": len(all_chunks), "tables": len(all_tables), "output_dir": str(outdir),
    }
    (outdir / "run_report.json").write_text(json.dumps(run_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone: {len(pdfs) - len(failures)}/{len(pdfs)} PDFs processed; "
          f"{len(calendar_chunks)} calendar records added; "
          f"{len(all_chunks)} total chunks, {len(all_tables)} total tables -> {outdir}")
    return 1 if failures and args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())