
import json
import torch
from pathlib import Path
from collections import Counter

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


INPUT_FILE = Path("data/processed/juet_extraction_fresh/all_chunks.jsonl")
OUTPUT_DIR = Path("data/processed/juet_chroma_db")

MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "juet_college_knowledge"
BATCH_SIZE = 16
EXPECTED_DIMENSION = 1024


def load_chunks():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File not found: {INPUT_FILE}")

    documents = []
    ids = []
    seen_ids = set()
    doc_types = Counter()

    with INPUT_FILE.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            chunk_id = record.get("id")
            text = record.get("text")
            metadata = record.get("metadata", {})

            if not chunk_id or not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid record at line {line_number}")

            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk ID: {chunk_id}")

            seen_ids.add(chunk_id)

            clean_metadata = {}

            for key, value in metadata.items():
                if value is None:
                    continue
                elif isinstance(value, (str, int, float, bool)):
                    clean_metadata[key] = value
                else:
                    clean_metadata[key] = json.dumps(
                        value, ensure_ascii=False
                    )

            clean_metadata["chunk_id"] = chunk_id

            doc_types[str(clean_metadata.get("doc_type", "unknown"))] += 1

            documents.append(
                Document(
                    page_content=text,
                    metadata=clean_metadata
                )
            )

            ids.append(chunk_id)

    if not documents:
        raise ValueError("No valid chunks found.")

    print("Total chunks:", len(documents))
    print("Document types:", dict(doc_types))

    return documents, ids


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)
    print("Loading chunks...")

    documents, ids = load_chunks()

    print("\nLoading BGE-M3 model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": device},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": BATCH_SIZE
        }
    )

    dimension = len(
        embeddings.embed_query("JUET college information")
    )

    if dimension != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected 1024 dimensions, got {dimension}"
        )

    print("Embedding dimensions:", dimension)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nCreating ChromaDB...")

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(OUTPUT_DIR),
        collection_metadata={"hnsw:space": "cosine"}
    )

    print("\nGenerating and storing embeddings...")

    total = len(documents)

    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)

        vectorstore.add_documents(
            documents=documents[start:end],
            ids=ids[start:end]
        )

        print(f"Processed {end}/{total}")

    stored_count = vectorstore._collection.count()

    if stored_count != total:
        raise RuntimeError(
            f"Count mismatch: expected {total}, found {stored_count}"
        )

    print("\nRunning retrieval test...")

    results = vectorstore.similarity_search(
        "When is registration for first-year students?",
        k=3
    )

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("Document:", result.metadata.get("doc"))
        print("Semester:", result.metadata.get("semester"))
        print("Content:", result.page_content[:300])

    report = {
        "total_chunks": total,
        "stored_vectors": stored_count,
        "embedding_model": MODEL_NAME,
        "embedding_dimension": dimension,
        "device": device,
        "collection": COLLECTION_NAME,
        "document_types": dict(Counter(
            str(doc.metadata.get("doc_type", "unknown"))
            for doc in documents
        ))
    }

    report_path = OUTPUT_DIR / "build_report.json"

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nSUCCESS!")
    print("Total vectors:", stored_count)
    print("Vector database:", OUTPUT_DIR.resolve())
    print("Build report:", report_path.resolve())


if __name__ == "__main__":
    main()
