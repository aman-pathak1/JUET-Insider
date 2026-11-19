#!/usr/bin/env python3
"""
Incrementally ingest juet_unanswered_queries_with_answers.pdf into the
EXISTING JUET query chunks file and the EXISTING ChromaDB collection.

Run this file from the JUET_College_Chatbot project root:
    python ingest_unanswered_qa.py

Destinations (no new folder/database is created):
    data/processed/juet_extraction_queries/all_chunks.jsonl
    data/processed/juet_chroma_db
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import fitz
import torch
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


ROOT = Path(__file__).resolve().parent

PDF_PATH = ROOT / "data" / "raw" / "juet_unanswered_queries_with_answers.pdf"

# Append to the existing query extraction output shown in your VS Code image.
CHUNKS_FILE = (
    ROOT / "data" / "processed" / "juet_extraction_queries" / "all_chunks.jsonl"
)

# Reuse the existing JUET database and collection. Never reset/recreate them.
CHROMA_DIR = ROOT / "data" / "processed" / "juet_chroma_db"
COLLECTION_NAME = "juet_college_knowledge"

MODEL_NAME = "BAAI/bge-m3"
EXPECTED_DIMENSION = 1024
BATCH_SIZE = 16
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


def clean_text(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def sha256_text(text: str) -> str:
    normalized = " ".join(text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def make_chunk_id(source_name: str, page: int, chunk_index: int, text: str) -> str:
    identity = f"{source_name}|{page}|{chunk_index}|{sha256_text(text)}"
    return "juet_unanswered_qa_" + hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:32]


def extract_chunks(pdf_path: Path):
    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"\nPDF not found:\n{pdf_path}\n\n"
            "Check that the PDF is inside the project's data/raw folder and "
            "that its filename is exactly:\n"
            "juet_unanswered_queries_with_answers.pdf"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    docs, ids = [], []
    with fitz.open(pdf_path) as pdf:
        print(f"PDF: {pdf_path.name}")
        print(f"Pages: {len(pdf)}")

        for page_index, page in enumerate(pdf):
            page_number = page_index + 1
            page_text = clean_text(page.get_text("text", sort=True))

            if not page_text:
                print(
                    f"[WARNING] Page {page_number} has no selectable text. "
                    "If it is scanned, OCR is required."
                )
                continue

            for chunk_index, chunk in enumerate(splitter.split_text(page_text)):
                chunk = chunk.strip()
                if not chunk:
                    continue

                chunk_id = make_chunk_id(
                    pdf_path.name, page_number, chunk_index, chunk
                )
                content_hash = sha256_text(chunk)

                metadata = {
                    "doc": pdf_path.name,
                    "source": str(pdf_path.relative_to(ROOT)),
                    "source_type": "manually_approved_unanswered_qa",
                    "doc_type": "approved_qa",
                    "content_type": "question_answer",
                    "section": "Manually answered previously unanswered JUET queries",
                    "page": page_number,
                    "page_start": page_number,
                    "page_end": page_number,
                    "chunk_index": chunk_index,
                    "chunk_id": chunk_id,
                    "content_hash": content_hash,
                    "index": True,
                }

                docs.append(Document(page_content=chunk, metadata=metadata))
                ids.append(chunk_id)

    if not docs:
        raise RuntimeError(
            "No text could be extracted from the PDF. "
            "Check whether it is scanned or password-protected."
        )

    return docs, ids


def read_jsonl_state(path: Path):
    ids, hashes = set(), set()
    if not path.exists():
        return ids, hashes

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSONL at {path}, line {line_number}: {exc}"
                ) from exc

            if row.get("id"):
                ids.add(str(row["id"]))
            text = row.get("text", "")
            if isinstance(text, str) and text.strip():
                hashes.add(sha256_text(text))

    return ids, hashes


def main():
    print("=" * 72)
    print("JUET MANUAL Q&A PDF -> EXISTING QUERIES JSONL + EXISTING CHROMADB")
    print("=" * 72)

    if not CHROMA_DIR.is_dir():
        raise FileNotFoundError(
            f"Existing ChromaDB directory not found:\n{CHROMA_DIR}\n"
            "This script will not create a separate database."
        )

    docs, ids = extract_chunks(PDF_PATH)
    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)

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

    dimension = len(embeddings.embed_query("JUET manually approved question answer"))
    if dimension != EXPECTED_DIMENSION:
        raise RuntimeError(
            f"Embedding dimension mismatch: expected {EXPECTED_DIMENSION}, "
            f"received {dimension}."
        )
    print(f"Embedding dimension verified: {dimension}")

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    json_ids, json_hashes = read_jsonl_state(CHUNKS_FILE)
    collection = vectorstore._collection
    before_count = collection.count()

    # Only check IDs generated for this PDF; do not scan or rebuild the full DB.
    existing_for_pdf = collection.get(ids=ids, include=["documents"])
    chroma_ids = set(existing_for_pdf.get("ids") or [])

    to_add_docs, to_add_ids = [], []
    jsonl_rows_to_append = []
    skipped_existing = 0
    skipped_duplicate_text = 0

    for doc, chunk_id in zip(docs, ids):
        content_hash = doc.metadata["content_hash"]

        if chunk_id in json_ids or chunk_id in chroma_ids:
            skipped_existing += 1

            # Repair JSONL if this vector was already inserted previously.
            if chunk_id in chroma_ids and chunk_id not in json_ids:
                jsonl_rows_to_append.append({
                    "id": chunk_id,
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                })
            continue

        if content_hash in json_hashes:
            skipped_duplicate_text += 1
            continue

        to_add_docs.append(doc)
        to_add_ids.append(chunk_id)
        jsonl_rows_to_append.append({
            "id": chunk_id,
            "text": doc.page_content,
            "metadata": doc.metadata,
        })
        json_ids.add(chunk_id)
        json_hashes.add(content_hash)

    print(f"\nExisting Chroma vectors: {before_count}")
    print(f"PDF chunks extracted: {len(docs)}")
    print(f"Already present (skipped): {skipped_existing}")
    print(f"Duplicate text in query JSONL (skipped): {skipped_duplicate_text}")
    print(f"New chunks to embed: {len(to_add_docs)}")

    added = 0
    for start in range(0, len(to_add_docs), BATCH_SIZE):
        batch_docs = to_add_docs[start:start + BATCH_SIZE]
        batch_ids = to_add_ids[start:start + BATCH_SIZE]
        vectorstore.add_documents(documents=batch_docs, ids=batch_ids)
        added += len(batch_docs)
        print(f"Embedded and added: {added}/{len(to_add_docs)}")

    # Write JSONL only after vector insertion succeeds.
    if jsonl_rows_to_append:
        with CHUNKS_FILE.open("a", encoding="utf-8") as handle:
            for row in jsonl_rows_to_append:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    after_count = collection.count()
    if after_count != before_count + added:
        raise RuntimeError(
            f"Chroma verification failed: expected {before_count + added}, "
            f"found {after_count}. Check the database before rerunning."
        )

    print("\n" + "=" * 72)
    print("INGESTION COMPLETED SUCCESSFULLY")
    print(f"New vectors added: {added}")
    print(f"Chroma vectors before: {before_count}")
    print(f"Chroma vectors after: {after_count}")
    print(f"Updated JSONL: {CHUNKS_FILE}")
    print(f"Existing ChromaDB: {CHROMA_DIR}")
    print(f"Collection: {COLLECTION_NAME}")
    print("=" * 72)


if __name__ == "__main__":
    main()
