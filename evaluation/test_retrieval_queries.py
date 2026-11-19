
import sys
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retrieval.retriever import JUETRetriever


retriever = JUETRetriever()

queries = [
    "When does the even semester start?",
    "When are the holidays?",
    "When does T3 start?",
    "When do even semester classes begin?",
    "When does T3 start, and when are the even semester holidays?",
    "When does the even semester start, and when does it end?",
    "When do even semester classes begin, and when do holidays start?",
    "What is the examination schedule and holiday schedule for the even semester?",
    "Compared with the odd semester, when does the even semester begin?",
    "What are the important academic dates for the even semester?"
]


def decompose_query(query):
    q = query.strip()

    # Comparison: odd semester vs even semester
    if re.search(r"compared with the odd semester", q, re.I):
        return [
            "When does the odd semester begin?",
            "When does the even semester begin?"
        ]

    # Start and end of semester
    match = re.search(
        r"when does the (even|odd) semester start,\s*and when does it end",
        q,
        re.I
    )
    if match:
        semester = match.group(1)
        return [
            f"When does the {semester} semester start?",
            f"When does the {semester} semester end?"
        ]

    # Classes and holidays
    match = re.search(
        r"when do (even|odd) semester classes begin,\s*and when do holidays start",
        q,
        re.I
    )
    if match:
        semester = match.group(1)
        return [
            f"When do {semester} semester classes begin?",
            f"When do holidays start in the {semester} semester?"
        ]

    # Examination and holiday schedule
    match = re.search(
        r"what is the examination schedule and holiday schedule for the (even|odd) semester",
        q,
        re.I
    )
    if match:
        semester = match.group(1)
        return [
            f"What is the examination schedule for the {semester} semester?",
            f"What is the holiday schedule for the {semester} semester?"
        ]

    # T3 and semester holidays
    match = re.search(
        r"when does (T-?3) start,\s*and when are the (even|odd) semester holidays",
        q,
        re.I
    )
    if match:
        test = match.group(1).upper().replace("-", "")
        semester = match.group(2)
        return [
            f"When does {test} start in the {semester} semester?",
            f"When are the holidays in the {semester} semester?"
        ]

    return [q]


all_results = []

for query_id, query in enumerate(queries, start=1):

    subqueries = decompose_query(query)

    print("\n" + "=" * 100)
    print(f"QUERY {query_id}: {query}")
    print("=" * 100)

    print("\nGenerated Subqueries:")
    for subquery in subqueries:
        print(" ->", subquery)

    for subquery_id, subquery in enumerate(subqueries, start=1):

        print("\n" + "-" * 100)
        print(f"SUBQUERY {subquery_id}: {subquery}")
        print("-" * 100)

        retrieved = retriever.search(subquery, k=5)

        if not retrieved:
            print("No chunks retrieved.")
            continue

        for rank, item in enumerate(retrieved, start=1):

            metadata = item.get("metadata", {})

            row = {
                "query_id": query_id,
                "original_query": query,
                "subquery_id": subquery_id,
                "subquery": subquery,
                "rank": rank,
                "chunk_id": item.get("id", ""),
                "distance": item.get("distance", ""),
                "semester": metadata.get("semester", ""),
                "source": metadata.get("source", metadata.get("doc", "")),
                "text": item.get("text", "")
            }

            all_results.append(row)

            print(f"\nRank: {rank}")
            print(f"Chunk ID: {row['chunk_id']}")
            print(f"Distance: {row['distance']}")
            print(f"Semester: {row['semester']}")
            print(f"Source: {row['source']}")
            print(f"Chunk Text:\n{row['text']}")
            print("-" * 80)


output_file = ROOT / "evaluation" / "retrieval_decomposition_results.csv"

with open(output_file, "w", newline="", encoding="utf-8-sig") as file:

    fieldnames = [
        "query_id",
        "original_query",
        "subquery_id",
        "subquery",
        "rank",
        "chunk_id",
        "distance",
        "semester",
        "source",
        "text"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_results)


print("\n" + "=" * 100)
print("RETRIEVAL TEST COMPLETED")
print(f"Total retrieved results: {len(all_results)}")
print(f"CSV saved at: {output_file}")
print("=" * 100)
