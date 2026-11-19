
import json
from pathlib import Path
from collections import Counter

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
DB = PROCESSED / "juet_chroma_db"

print("\n========== JSONL DIAGNOSTICS ==========")

files = sorted(PROCESSED.glob("juet_extraction_*/all_chunks.jsonl"))

index_counts = Counter()
matches = []

for file in files:
    print(f"\nScanning: {file.parent.name}")

    with file.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = str(record.get("text", ""))
            metadata = record.get("metadata") or {}

            index_counts[str(metadata.get("index", "MISSING"))] += 1

            if "machine learning" in text.lower():
                matches.append((file.parent.name, text, metadata))

print("\nIndex metadata distribution:")
print(index_counts)

print("\nMachine Learning chunks found:", len(matches))

for folder, text, metadata in matches[:15]:
    print("\nFolder:", folder)
    print("Document:", metadata.get("doc"))
    print("Section:", metadata.get("section"))
    print("Index:", metadata.get("index"))
    print("Text:", text[:1000])

print("\n========== CHROMADB DIAGNOSTICS ==========")

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

db = Chroma(
    collection_name="juet_college_knowledge",
    embedding_function=embeddings,
    persist_directory=str(DB)
)

collection = db._collection

print("Total vectors:", collection.count())

for term in ["Machine Learning", "Machine Learning faculty", "teaches Machine Learning"]:
    print(f"\nSearching Chroma for: {term}")

    result = collection.get(
        where_document={"$contains": term},
        limit=10,
        include=["documents", "metadatas"]
    )

    print("Exact text matches:", len(result["ids"]))

    for doc, metadata in zip(result["documents"], result["metadatas"]):
        print("\nDocument:", metadata.get("doc"))
        print("Section:", metadata.get("section"))
        print("Index:", metadata.get("index"))
        print("Text:", doc[:700])
