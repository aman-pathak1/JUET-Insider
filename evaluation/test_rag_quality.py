import json
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from retrieval.retriever import JUETRetriever

DATASET_PATH = BASE_DIR / "evaluation" / "test_dataset.json"
RESULTS_PATH = BASE_DIR / "evaluation" / "results.json"

TOP_K = 5


def normalize(value):
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(value or "").lower()
    ).strip()


def get_source_names(metadata):
    names = []

    for key in (
        "doc",
        "source",
        "source_file",
        "file_name",
        "filename",
        "file_path",
        "source_path"
    ):
        value = metadata.get(key)

        if value:
            value = str(value).replace("\\", "/")
            names.append(Path(value).name)
            names.append(value)

    return [normalize(name) for name in names]


def get_page_range(metadata):
    start = metadata.get(
        "page_start",
        metadata.get("page", metadata.get("source_page"))
    )

    end = metadata.get(
        "page_end",
        metadata.get("page", metadata.get("source_page"))
    )

    try:
        return int(start), int(end)
    except (TypeError, ValueError):
        return None, None


def page_range_matches(metadata, expected_pages):
    if not expected_pages:
        return True

    start, end = get_page_range(metadata)

    if start is None or end is None:
        return False

    return any(
        start <= int(page) <= end
        for page in expected_pages
    )


def get_covered_pages(metadata, expected_pages):
    start, end = get_page_range(metadata)

    if start is None or end is None:
        return []

    return [
        int(page)
        for page in expected_pages
        if start <= int(page) <= end
    ]


def content_matches(text, relevant_terms):
    """
    relevant_terms:
    - String: term must exist.
    - List of strings: at least one alternative must exist.
    - All groups must match.
    """

    normalized_text = normalize(text)

    for group in relevant_terms:
        alternatives = group if isinstance(group, list) else [group]

        matched = any(
            normalize(term) in normalized_text
            for term in alternatives
        )

        if not matched:
            return False

    return True


def is_relevant(result, expected_sources):
    metadata = result.get("metadata", {})
    text = result.get("text", "")

    retrieved_names = get_source_names(metadata)

    for expected in expected_sources:
        expected_doc = normalize(expected.get("doc", ""))
        expected_pages = expected.get("pages", [])
        relevant_terms = expected.get("relevant_terms", [])

        doc_match = any(
            expected_doc in name or name in expected_doc
            for name in retrieved_names
            if expected_doc and name
        )

        if not doc_match:
            continue

        if not page_range_matches(metadata, expected_pages):
            continue

        if not content_matches(text, relevant_terms):
            continue

        return True

    return False


def get_relevant_pages(results, expected_sources):
    covered_pages = set()

    for result in results:
        if not is_relevant(result, expected_sources):
            continue

        metadata = result.get("metadata", {})

        for expected in expected_sources:
            expected_doc = normalize(expected.get("doc", ""))

            retrieved_names = get_source_names(metadata)

            doc_match = any(
                expected_doc in name or name in expected_doc
                for name in retrieved_names
                if expected_doc and name
            )

            if not doc_match:
                continue

            pages = get_covered_pages(
                metadata,
                expected.get("pages", [])
            )

            covered_pages.update(pages)

    return sorted(covered_pages)


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    retriever = JUETRetriever()

    results = []

    total_precision = 0
    total_recall = 0
    total_mrr = 0

    evaluated_cases = 0
    unanswerable_cases = 0

    print("\nJUET RAG RETRIEVAL EVALUATION")
    print("=" * 60)
    print(f"Total test questions: {len(test_cases)}")
    print(f"Top K: {TOP_K}")
    print("=" * 60)

    for test in test_cases:
        question_id = test["id"]
        question = test["question"]
        expected_sources = test.get("expected_sources", [])
        answerable = test.get("answerable", True)

        print(f"\nTesting: {question_id}")
        print(f"Question: {question}")

        retrieved = retriever.search(
            question,
            k=TOP_K
        )

        relevant_ranks = []

        for rank, item in enumerate(retrieved, start=1):
            if is_relevant(item, expected_sources):
                relevant_ranks.append(rank)

        if answerable:
            evaluated_cases += 1

            precision = len(relevant_ranks) / TOP_K

            expected_pages = set()

            for source in expected_sources:
                expected_pages.update(
                    int(page)
                    for page in source.get("pages", [])
                )

            covered_pages = get_relevant_pages(
                retrieved,
                expected_sources
            )

            recall = (
                len(set(covered_pages)) / len(expected_pages)
                if expected_pages else 0.0
            )

            mrr = (
                1.0 / relevant_ranks[0]
                if relevant_ranks else 0.0
            )

            total_precision += precision
            total_recall += recall
            total_mrr += mrr

        else:
            unanswerable_cases += 1

            precision = None
            recall = None
            mrr = None
            covered_pages = []

        retrieved_documents = []

        for rank, item in enumerate(retrieved, start=1):
            metadata = item.get("metadata", {})

            relevant = (
                is_relevant(item, expected_sources)
                if answerable else False
            )

            retrieved_documents.append({
                "rank": rank,
                "text": item.get("text", ""),
                "metadata": metadata,
                "distance": item.get("distance"),
                "relevant": relevant
            })

        case_result = {
            "id": question_id,
            "question": question,
            "expected_answer": test.get("expected_answer"),
            "answerable": answerable,
            "retrieved_count": len(retrieved),
            "relevant_ranks": relevant_ranks,
            "covered_expected_pages": covered_pages,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "mrr": mrr,
            "retrieved_documents": retrieved_documents
        }

        results.append(case_result)

        print(f"Retrieved: {len(retrieved)}")
        print(f"Relevant ranks: {relevant_ranks}")

        if answerable:
            print(f"Covered expected pages: {covered_pages}")
            print(f"Precision@{TOP_K}: {precision:.4f}")
            print(f"Recall@{TOP_K}: {recall:.4f}")
            print(f"MRR: {mrr:.4f}")
        else:
            print("Unanswerable test: retrieval metrics skipped")

    if evaluated_cases:
        mean_precision = total_precision / evaluated_cases
        mean_recall = total_recall / evaluated_cases
        mean_mrr = total_mrr / evaluated_cases
    else:
        mean_precision = 0
        mean_recall = 0
        mean_mrr = 0

    summary = {
        "total_test_cases": len(test_cases),
        "answerable_cases_evaluated": evaluated_cases,
        "unanswerable_cases": unanswerable_cases,
        "top_k": TOP_K,
        "mean_precision_at_k": round(mean_precision, 4),
        "mean_recall_at_k": round(mean_recall, 4),
        "mean_mrr": round(mean_mrr, 4),
        "recall_definition": "Expected page coverage among retrieved relevant chunks"
    }

    output = {
        "summary": summary,
        "results": results
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()