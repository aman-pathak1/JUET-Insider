
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.retriever import JUETRetriever

retriever = JUETRetriever()

queries = [
    "When does the odd semester start?",
    "Explain T1 T2 T3 evaluation scheme"
]

for query in queries:
    print("\nQUERY:", query)

    results = retriever.search(query, k=3)

    for i, doc in enumerate(results, 1):
        print(f"\nDOCUMENT {i}")
        print("METADATA:", doc["metadata"])
        print("TEXT:", doc["text"][:300])
        print("-" * 60)
