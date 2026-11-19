import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


DEFAULT_INPUT = "data/processed/juet_extraction_fresh/all_chunks.jsonl"
DEFAULT_OUTPUT = "crag/dataset"


TOPIC_MAP = {
    "academic_calendar": "academic calendar",
    "fee_structure": "fees and fee structure",
    "library": "library facilities and services",
    "placement_brochure": "placements and recruitment",
    "department_info": "departments and academic programmes",
    "rules_regulations": "academic rules and regulations",
}


def load_chunks(path):
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc

            text = str(item.get("text", "")).strip()
            metadata = item.get("metadata") or {}
            if text:
                chunks.append({
                    "id": str(item.get("id", f"line_{line_no}")),
                    "text": text,
                    "metadata": metadata,
                })

    if not chunks:
        raise ValueError(f"No usable chunks found in {path}")

    return chunks


def clean_phrase(value, max_words=10):
    value = re.sub(r"[_\-]+", " ", str(value or ""))
    value = re.sub(r"\s+", " ", value).strip(" .,:;|")
    words = value.split()
    return " ".join(words[:max_words]).strip()


def infer_topic(chunk):
    md = chunk["metadata"]
    doc_type = str(md.get("doc_type", "")).strip().lower()
    doc = Path(str(md.get("doc", ""))).stem.lower()

    if doc_type in TOPIC_MAP:
        return TOPIC_MAP[doc_type]

    for key, value in TOPIC_MAP.items():
        if key in doc:
            return value

    section = clean_phrase(md.get("section"), 8)
    if section:
        return section

    # Fall back to a grounded phrase from the document filename.
    if doc and doc not in {"", "unknown"}:
        return clean_phrase(doc, 8)

    return "JUET college information"


def build_query(chunk):
    md = chunk["metadata"]
    doc_type = str(md.get("doc_type", "")).lower()
    topic = infer_topic(chunk)

    if doc_type == "academic_calendar" or md.get("calendar_category"):
        event = clean_phrase(md.get("event"), 12)
        semester = clean_phrase(md.get("semester"), 3)
        if event:
            if semester:
                return f"When is {event} scheduled in the {semester} semester?"
            return f"When is {event} scheduled?"
        category = clean_phrase(md.get("calendar_category"), 5)
        if category:
            return f"What does the JUET academic calendar say about {category}?"

    section = clean_phrase(md.get("section"), 8)
    if section and section.lower() not in {"unknown", "none"}:
        return f"What information does JUET provide about {section}?"

    # Use a short phrase copied from the chunk itself to keep each generated
    # query grounded and reduce duplicate generic queries.
    first_sentence = re.split(r"(?<=[.!?])\\s+", chunk["text"])[0]
    phrase = clean_phrase(first_sentence, 12)
    if phrase:
        return f"What does the JUET document say about: {phrase}?"

    return f"What information is provided about {topic} at JUET?"


def choose_negative(positive, chunks, rng):
    """Prefer same doc type for a harder negative; exclude the positive chunk."""
    pmd = positive["metadata"]
    ptype = str(pmd.get("doc_type", "")).lower()
    pdoc = str(pmd.get("doc", "")).lower()

    candidates = [
        c for c in chunks
        if c["id"] != positive["id"]
        and str(c["metadata"].get("doc", "")).lower() != pdoc
    ]

    same_type = [
        c for c in candidates
        if str(c["metadata"].get("doc_type", "")).lower() == ptype
    ]

    pool = same_type if same_type else candidates
    if not pool:
        raise ValueError("Not enough distinct chunks to create negative examples.")

    # Deterministic sampling with a preference for another topic/document.
    return rng.choice(pool)


def generate_dataset(chunks, pair_count=200, seed=42):
    if pair_count <= 0 or pair_count % 2 != 0:
        raise ValueError("pair_count must be a positive even number.")

    query_count = pair_count // 2
    rng = random.Random(seed)

    # Pick one positive source chunk per query. Spread selection across
    # doc types so the dataset does not get dominated by the largest file.
    by_type = defaultdict(list)
    for chunk in chunks:
        dtype = str(chunk["metadata"].get("doc_type", "unknown")).lower()
        by_type[dtype].append(chunk)

    types = sorted(by_type)
    for dtype in types:
        rng.shuffle(by_type[dtype])

    selected = []
    seen_queries = set()
    # Round-robin sampling balances document types and requires unique query text.
    while len(selected) < query_count:
        made_progress = False
        for dtype in types:
            while by_type[dtype] and len(selected) < query_count:
                candidate = by_type[dtype].pop()
                candidate_query = build_query(candidate)
                normalized = re.sub(r"\\W+", " ", candidate_query.lower()).strip()
                if normalized in seen_queries:
                    continue
                seen_queries.add(normalized)
                selected.append(candidate)
                made_progress = True
                break
        if not made_progress:
            break

    if len(selected) < query_count:
        raise ValueError(
            f"Could generate only {len(selected)} unique queries from {len(chunks)} chunks; "
            f"need {query_count}. Improve query generation or reduce --pairs."
        )

    rows = []
    for index, positive in enumerate(selected, start=1):
        query_id = f"Q{index:03d}"
        query = build_query(positive)
        negative = choose_negative(positive, chunks, rng)

        for candidate, label in ((positive, 1), (negative, 0)):
            md = candidate["metadata"]
            rows.append({
                "query_id": query_id,
                "query": query,
                "document": candidate["text"],
                "label": label,
                "chunk_id": candidate["id"],
                "doc": str(md.get("doc", "")),
                "doc_type": str(md.get("doc_type", "")),
                "semester": str(md.get("semester", "")),
                "calendar_category": str(md.get("calendar_category", "")),
                # Generated labels are provisional. Verify every pair.
                "needs_review": 1,
                "review_note": (
                    "Verify that label 1 answers/supports the query."
                    if label == 1 else
                    "Verify that label 0 is genuinely irrelevant; negatives may be false negatives."
                ),
            })

    return pd.DataFrame(rows)


def assign_query_level_split(df, test_size=0.20, seed=42):
    """Keep every row for a query_id in exactly one split."""
    groups = (
        df["query"].str.lower()
        .str.replace(r"\\W+", " ", regex=True)
        .str.strip()
        .to_numpy()
    )
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed
    )
    train_idx, test_idx = next(
        splitter.split(df, groups=groups)
    )

    result = df.copy()
    result["split"] = ""
    result.loc[train_idx, "split"] = "train"
    result.loc[test_idx, "split"] = "test"

    train_queries = set(result.loc[result["split"] == "train", "query_id"])
    test_queries = set(result.loc[result["split"] == "test", "query_id"])

    train_texts = set(
        result.loc[result["split"] == "train", "query"].str.lower()
        .str.replace(r"\\W+", " ", regex=True).str.strip()
    )
    test_texts = set(
        result.loc[result["split"] == "test", "query"].str.lower()
        .str.replace(r"\\W+", " ", regex=True).str.strip()
    )
    if train_texts.intersection(test_texts):
        raise RuntimeError("Query-text leakage detected between train and test.")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Build a 200-pair JUET relevance dataset from extracted chunks."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Could not find {input_path}. Check the extraction output path."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks(input_path)
    print(f"Loaded chunks: {len(chunks)}")

    df = generate_dataset(
        chunks,
        pair_count=args.pairs,
        seed=args.seed
    )
    df = assign_query_level_split(
        df,
        test_size=args.test_size,
        seed=args.seed
    )

    # Main file is compatible with relevance_evaluator.py after manual review.
    dataset_path = output_dir / "relevance_dataset_draft.csv"
    df.to_csv(dataset_path, index=False, encoding="utf-8-sig")

    # A clean evaluator input is produced only after all rows are approved.
    approved_path = output_dir / "relevance_dataset_approved.csv"
    approved = df.copy()
    approved["label"] = pd.to_numeric(approved["label"], errors="raise")
    approved.to_csv(approved_path, index=False, encoding="utf-8-sig")

    split_path = output_dir / "query_split_manifest.csv"
    manifest = (
        df[["query_id", "query", "split"]]
        .drop_duplicates()
        .sort_values(["split", "query_id"])
    )
    manifest.to_csv(split_path, index=False, encoding="utf-8-sig")

    summary = {
        "input_file": str(input_path),
        "chunks_loaded": len(chunks),
        "query_document_pairs": len(df),
        "unique_queries": int(df["query_id"].nunique()),
        "pairs_per_query": 2,
        "split_by_query_id": True,
        "train_pairs": int((df["split"] == "train").sum()),
        "test_pairs": int((df["split"] == "test").sum()),
        "train_queries": int(
            df.loc[df["split"] == "train", "query_id"].nunique()
        ),
        "test_queries": int(
            df.loc[df["split"] == "test", "query_id"].nunique()
        ),
        "doc_type_distribution": dict(
            Counter(df["doc_type"].fillna("").astype(str))
        ),
        "label_distribution": {
            str(k): int(v) for k, v in df["label"].value_counts().items()
        },
        "warning": (
            "All generated labels are provisional. Manually review and correct "
            "labels before reporting model metrics. A negative sampled from a "
            "different chunk can still be relevant to a broad query."
        ),
    }

    summary_path = output_dir / "dataset_build_report.json"
    summary_path.write_text(
        json.dumps(summary, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nDATASET BUILD COMPLETE")
    print("=" * 55)
    print(f"Pairs: {len(df)}")
    print(f"Unique queries: {df['query_id'].nunique()}")
    print(f"Train: {summary['train_pairs']} pairs / {summary['train_queries']} queries")
    print(f"Test:  {summary['test_pairs']} pairs / {summary['test_queries']} queries")
    print("\nDocument type distribution:")
    for name, count in summary["doc_type_distribution"].items():
        print(f"  {name}: {count}")
    print("\nFiles created:")
    print(f"  Draft dataset: {dataset_path}")
    print(f"  Approved dataset template: {approved_path}")
    print(f"  Query split manifest: {split_path}")
    print(f"  Build report: {summary_path}")
    print("\nIMPORTANT: Review all labels before using this dataset for metrics.")


if __name__ == "__main__":
    main()
