from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retrieval.retriever import JUETRetriever

retriever = JUETRetriever()

queries = [
    ("When do classes begin?", "even"),
    ("When does T3 start?", "even"),
    ("When are the holidays?", "odd"),
]

for query, semester in queries:
    print(f"\nQuery: {query}")
    print(f"Expected semester: {semester}")

    results = retriever.search(
        query,
        k=5,
        filters={"semester": semester}
    )

    for i, result in enumerate(results, 1):
        metadata = result["metadata"]

        print(
            f"Rank {i} | "
            f"Semester: {metadata.get('semester')} | "
            f"Distance: {result['distance']:.4f}"
        )
        print(result["text"][:250])
        print("-" * 60)
print("\nMETADATA CHECK")

results = retriever.search(
    "When are the holidays?",
    k=10,
    filters={"semester": "odd"}
)

for result in results:
    print(result["metadata"])