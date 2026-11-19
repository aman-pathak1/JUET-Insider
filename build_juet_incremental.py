
#!/usr/bin/env python3

"""
Incrementally ingest one already-extracted JUET PDF into the existing Chroma collection.

Run from project root:
    python build_juet_incremental.py
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


ROOT = Path(__file__).resolve().parent

EXTRACT_DIR = ROOT / "data" / "processed" / "juet_extraction_placement"
CHUNKS_FILE = EXTRACT_DIR / "all_chunks.jsonl"

INPUT_PDF = (
    ROOT
    / "data"
    / "raw"
    / "JUET_Placement_and_Career_Development_Profile_2026_Updated.pdf"
)

CHROMA_DIR = ROOT / "data" / "processed" / "juet_chroma_db"

MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "juet_college_knowledge"
BATCH_SIZE = 16
EXPECTED_DIMENSION = 1024

TEST_QUERY = "When is registration for first-year students?"


def normalized_text_hash(text: str) -> str:
    normalized = " ".join(text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_new_chunks(chunks_file: Path):
    documents = []
    ids = []
    seen_in_file = set()
    doc_types = Counter()
    invalid = 0

    with chunks_file.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            chunk_id = record.get("id")
            content = record.get("text")
            metadata = record.get("metadata") or {}

            if not chunk_id or not isinstance(content, str) or not content.strip():
                invalid += 1
                print(f"[SKIP] Invalid chunk at line {line_number}")
                continue

            chunk_id = str(chunk_id)

            if chunk_id in seen_in_file:
                raise ValueError(
                    f"Duplicate chunk ID in extraction output: {chunk_id}"
                )

            seen_in_file.add(chunk_id)

            clean_metadata = {}

            for key, value in metadata.items():

                if value is None:
                    continue

                if isinstance(value, (str, int, float, bool)):
                    clean_metadata[key] = value
                else:
                    clean_metadata[key] = json.dumps(
                        value, ensure_ascii=False
                    )

            clean_metadata["chunk_id"] = chunk_id
            clean_metadata["content_hash"] = normalized_text_hash(content)

            doc_types[str(clean_metadata.get("doc_type", "unknown"))] += 1

            documents.append(
                Document(
                    page_content=content,
                    metadata=clean_metadata
                )
            )

            ids.append(chunk_id)

    if not documents:
        raise RuntimeError(
            "No valid chunks were found in the extraction output."
        )

    print(f"Extracted chunks loaded: {len(documents)}")
    print(f"Invalid chunks skipped: {invalid}")
    print(f"Document types: {dict(doc_types)}")

    return documents, ids, doc_types, invalid


def get_existing_state(vectorstore: Chroma):

    collection = vectorstore._collection
    existing_count = collection.count()

    existing_ids = set()
    existing_hashes = set()

    if existing_count:

        result = collection.get(include=["documents"])

        existing_ids = set(result.get("ids") or [])

        for content in result.get("documents") or []:

            if content:
                existing_hashes.add(normalized_text_hash(content))

    return existing_count, existing_ids, existing_hashes


def main():

    print("=" * 68)
    print("JUET INCREMENTAL CHUNKS -> BGE-M3 -> CHROMADB PIPELINE")
    print("=" * 68)

    if not CHUNKS_FILE.is_file():
        raise FileNotFoundError(
            f"Extracted chunks file not found: {CHUNKS_FILE}"
        )

    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            f"Existing ChromaDB not found at {CHROMA_DIR}. "
            "This script only appends to an existing database."
        )

    print(f"Using existing extracted chunks: {CHUNKS_FILE}")

    documents, ids, doc_types, invalid = load_new_chunks(
        CHUNKS_FILE
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nEmbedding device: {device}")
    print(f"Loading embedding model: {MODEL_NAME}")

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": device},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": BATCH_SIZE,
        },
    )

    dimension = len(
        embeddings.embed_query("JUET college information")
    )

    if dimension != EXPECTED_DIMENSION:
        raise RuntimeError(
            f"Embedding dimension mismatch: "
            f"expected {EXPECTED_DIMENSION}, got {dimension}"
        )

    print(f"Embedding dimension verified: {dimension}")

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    before_count, existing_ids, existing_hashes = (
        get_existing_state(vectorstore)
    )

    print(f"\nExisting Chroma vectors: {before_count}")

    new_documents = []
    new_ids = []

    skipped_existing_id = 0
    skipped_duplicate_text = 0

    batch_hashes = set()

    for doc, chunk_id in zip(documents, ids):

        if chunk_id in existing_ids:
            skipped_existing_id += 1
            continue

        content_hash = doc.metadata["content_hash"]

        if (
            content_hash in existing_hashes
            or content_hash in batch_hashes
        ):
            skipped_duplicate_text += 1
            continue

        new_documents.append(doc)
        new_ids.append(chunk_id)

        batch_hashes.add(content_hash)

    print(f"Already-existing IDs skipped: {skipped_existing_id}")
    print(f"Duplicate text chunks skipped: {skipped_duplicate_text}")
    print(f"New chunks to embed: {len(new_documents)}")

    added = 0

    for start in range(0, len(new_documents), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(new_documents))

        vectorstore.add_documents(
            documents=new_documents[start:end],
            ids=new_ids[start:end],
        )

        added += end - start

        print(
            f"Stored new chunks: {added}/{len(new_documents)}"
        )

    after_count = vectorstore._collection.count()

    expected_count = before_count + added

    if after_count != expected_count:
        raise RuntimeError(
            f"Chroma count verification failed: "
            f"expected {expected_count}, got {after_count}"
        )

    print("\nRunning retrieval smoke test...")

    results = vectorstore.similarity_search(
        TEST_QUERY,
        k=3
    )

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")

        print("Document:", result.metadata.get("doc"))

        print(
            "Page:",
            result.metadata.get("page_start"),
            "-",
            result.metadata.get("page_end"),
        )

        print(
            "Content:",
            result.page_content[:350].replace("\n", " ")
        )

    report = {
        "input_pdf": str(INPUT_PDF),
        "extraction_output": str(EXTRACT_DIR),
        "chunks_file": str(CHUNKS_FILE),
        "collection": COLLECTION_NAME,
        "chroma_path": str(CHROMA_DIR),
        "embedding_model": MODEL_NAME,
        "embedding_dimension": dimension,
        "device": device,
        "extracted_chunks": len(documents),
        "new_chunks_added": added,
        "skipped_existing_ids": skipped_existing_id,
        "skipped_duplicate_text": skipped_duplicate_text,
        "invalid_chunks_skipped": invalid,
        "vectors_before": before_count,
        "vectors_after": after_count,
        "document_types_in_extraction": dict(doc_types),
        "test_query": TEST_QUERY,
        "retrieval_test_results": [
            {
                "doc": item.metadata.get("doc"),
                "page_start": item.metadata.get("page_start"),
                "page_end": item.metadata.get("page_end"),
                "content_preview": item.page_content[:250],
            }
            for item in results
        ],
    }

    report_path = (
        CHROMA_DIR / "incremental_ingestion_report.json"
    )

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Vectors before: {before_count}")
    print(f"New vectors added: {added}")
    print(f"Vectors now: {after_count}")
    print(f"Report: {report_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()
