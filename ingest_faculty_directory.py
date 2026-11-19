
import re
import json
import hashlib
from pathlib import Path

import fitz
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# =========================
# CONFIGURATION
# =========================

PDF_PATH = Path("data/raw/JUET_Faculty_Directory.pdf")

OUTPUT_DIR = Path("data/processed/juet_extraction_faculty")
OUTPUT_JSONL = OUTPUT_DIR / "all_chunks.jsonl"

CHROMA_DIR = "data/processed/juet_chroma_db"
COLLECTION_NAME = "juet_college_knowledge"

EMBEDDING_MODEL = "BAAI/bge-m3"
BATCH_SIZE = 16

EXPECTED_FACULTY_COUNT = 73

SOURCE_URL = "https://www.juet.ac.in/jaypee/faculty"


# =========================
# PDF EXTRACTION
# =========================

def extract_pdf_text(pdf_path):
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    document = fitz.open(pdf_path)

    pages = []

    for page in document:
        text = page.get_text("text")

        lines = []

        for line in text.splitlines():
            line = line.strip()

            if not line:
                continue

            if line.startswith("JUET Faculty Directory"):
                continue

            if re.fullmatch(r"Page \d+", line):
                continue

            lines.append(line)

        pages.append("\n".join(lines))

    document.close()

    return "\n".join(pages)


# =========================
# FACULTY RECORD PARSING
# =========================

FACULTY_START = re.compile(r"^\d+\.\s+(.+)$")

FIELD_LABELS = [
    "Designation (as listed)",
    "Qualification (as listed)",
    "Areas of Interest",
    "Research Interests",
    "Brief Profile",
    "Email",
    "Contact / Extension",
    "Experience",
    "Thesis Supervision",
    "Publications",
    "Profile URL",
    "Teaching Subject",
]


def parse_faculty_records(pdf_text):

    records = []
    current = None
    current_field = None

    for line in pdf_text.splitlines():

        line = line.strip()

        if not line:
            continue

        match = FACULTY_START.match(line)

        if match:

            if current:
                records.append(current)

            current = {
                "faculty_name": match.group(1).strip()
            }

            current_field = None
            continue

        if current is None:
            continue

        field_found = False

        for label in FIELD_LABELS:

            prefix = label + ":"

            if line.startswith(prefix):

                value = line[len(prefix):].strip()

                current[label] = value
                current_field = label

                field_found = True
                break

        if field_found:
            continue

        # Handle wrapped PDF lines
        if current_field and line:

            previous = current.get(current_field, "")

            current[current_field] = (
                previous + " " + line
            ).strip()

    if current:
        records.append(current)

    return records


# =========================
# CHUNK GENERATION
# =========================

def create_chunk(record):

    faculty_name = record["faculty_name"]

    lines = [
        f"Faculty member: {faculty_name}",
        "Institution: Jaypee University of Engineering and Technology (JUET), Guna",
    ]

    for field in FIELD_LABELS:

        value = record.get(field)

        if value:
            lines.append(f"{field}: {value}")

    text = "\n".join(lines)

    chunk_id = hashlib.sha256(
        f"juet_faculty_{faculty_name}".encode("utf-8")
    ).hexdigest()

    metadata = {
        "chunk_id": chunk_id,
        "doc": "JUET Faculty Directory",
        "source": "JUET_Faculty_Directory.pdf",
        "section": "Faculty Directory",
        "content_type": "faculty_profile",
        "faculty_name": faculty_name,
        "source_url": SOURCE_URL,
        "index": True,
    }

    return {
        "id": chunk_id,
        "text": text,
        "metadata": metadata,
    }


# =========================
# SAVE JSONL
# =========================

def save_chunks(chunks):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_JSONL,
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print(f"Saved chunks: {OUTPUT_JSONL}")


# =========================
# CHROMADB INGESTION
# =========================

def ingest_into_chromadb(chunks):

    print("\nLoading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": BATCH_SIZE,
        },
    )

    print("Connecting to existing ChromaDB...")

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )

    existing_ids = set()

    chunk_ids = [chunk["id"] for chunk in chunks]

    for start in range(0, len(chunk_ids), 500):

        batch_ids = chunk_ids[start:start + 500]

        result = vectorstore.get(ids=batch_ids)

        existing_ids.update(result.get("ids", []))

    new_chunks = [
        chunk
        for chunk in chunks
        if chunk["id"] not in existing_ids
    ]

    print(f"Total faculty chunks: {len(chunks)}")
    print(f"Already existing: {len(existing_ids)}")
    print(f"New chunks to insert: {len(new_chunks)}")

    if not new_chunks:
        print("All faculty records already exist. Nothing to insert.")
        return

    for start in range(0, len(new_chunks), BATCH_SIZE):

        batch = new_chunks[start:start + BATCH_SIZE]

        vectorstore.add_texts(
            texts=[item["text"] for item in batch],
            metadatas=[item["metadata"] for item in batch],
            ids=[item["id"] for item in batch],
        )

        print(
            f"Inserted {min(start + BATCH_SIZE, len(new_chunks))}"
            f"/{len(new_chunks)}"
        )

    print("\nFaculty ingestion completed.")

    print(
        "Total vectors in collection:",
        vectorstore._collection.count()
    )


# =========================
# MAIN
# =========================

def main():

    print("=" * 55)
    print("JUET FACULTY DIRECTORY INGESTION")
    print("=" * 55)

    print("\nExtracting PDF...")

    pdf_text = extract_pdf_text(PDF_PATH)

    print("Parsing faculty records...")

    records = parse_faculty_records(pdf_text)

    print(f"Faculty records extracted: {len(records)}")

    if len(records) != EXPECTED_FACULTY_COUNT:

        raise ValueError(
            f"Expected {EXPECTED_FACULTY_COUNT} faculty records, "
            f"but extracted {len(records)}. "
            "Check PDF parsing before inserting embeddings."
        )

    chunks = [
        create_chunk(record)
        for record in records
    ]

    # Add source coverage note as a separate chunk
    coverage_text = (
        "JUET Faculty Directory source coverage note. "
        "The directory contains 73 faculty records. "
        "This is a directory-level extraction, not a complete "
        "crawl of every individual faculty profile. "
        "Only the first profile was opened for detailed biography, "
        "publication and thesis supervision information. "
        "Department assignments and unverified fields are not "
        "provided. Missing information means it was not verified; "
        "it does not mean the information does not exist. "
        f"Official source: {SOURCE_URL}"
    )

    coverage_id = hashlib.sha256(
        b"juet_faculty_directory_coverage_note"
    ).hexdigest()

    chunks.append({
        "id": coverage_id,
        "text": coverage_text,
        "metadata": {
            "chunk_id": coverage_id,
            "doc": "JUET Faculty Directory",
            "source": "JUET_Faculty_Directory.pdf",
            "section": "Source Coverage Notes",
            "content_type": "source_notes",
            "source_url": SOURCE_URL,
            "index": True,
        },
    })

    print(f"Total chunks created: {len(chunks)}")

    save_chunks(chunks)

    ingest_into_chromadb(chunks)

    print("\nAll steps completed successfully.")


if __name__ == "__main__":
    main()
