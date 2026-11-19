
import re
import json
import hashlib
from pathlib import Path
from datetime import datetime

import fitz
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# CONFIGURATION
# ============================================================

PDF_PATH = Path("data/raw/JUET_Training_Placement_Cell_Complete.pdf")

OUTPUT_DIR = Path("data/processed/juet_extraction_placement")
OUTPUT_JSONL = OUTPUT_DIR / "all_chunks.jsonl"

CHROMA_DIR = "data/processed/juet_chroma_db"
COLLECTION_NAME = "juet_college_knowledge"

EMBEDDING_MODEL = "BAAI/bge-m3"

BATCH_SIZE = 16

SOURCE_URL = (
    "https://www.juet.ac.in/jaypee/training-placement-cell"
)

SOURCE_NAME = "JUET Training and Placement Cell"

# Keep the same model and normalization settings as your
# existing ChromaDB ingestion pipeline.


# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_pdf_text(pdf_path: Path) -> list:

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path.resolve()}"
        )

    document = fitz.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text", sort=True)

        lines = []

        for line in text.splitlines():

            line = line.strip()

            if not line:
                continue

            # Remove repeated footer/header text
            if "JUET Training & Placement Cell — Structured Reference" in line:
                continue

            if re.fullmatch(r"Page \d+", line):
                continue

            lines.append(line)

        page_text = "\n".join(lines)

        pages.append({
            "page": page_number,
            "text": page_text
        })

    document.close()

    return pages


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text: str) -> str:

    text = text.replace("\x00", " ")

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# ============================================================
# SECTION DETECTION
# ============================================================

SECTION_PATTERN = re.compile(
    r"^(\d{1,2})\.\s+(.+)$"
)


def extract_sections(pages: list) -> list:

    sections = []

    current_section = {
        "number": 0,
        "title": "Document Introduction",
        "content": [],
        "pages": []
    }

    for page_data in pages:

        page_number = page_data["page"]

        for line in page_data["text"].splitlines():

            line = line.strip()

            if not line:
                continue

            match = SECTION_PATTERN.match(line)

            if match:

                if current_section["content"]:

                    sections.append(current_section)

                current_section = {
                    "number": int(match.group(1)),
                    "title": match.group(2).strip(),
                    "content": [],
                    "pages": []
                }

                continue

            current_section["content"].append(line)

            if page_number not in current_section["pages"]:
                current_section["pages"].append(page_number)

    if current_section["content"]:
        sections.append(current_section)

    return sections


# ============================================================
# SEMANTIC CONTENT TYPE CLASSIFICATION
# ============================================================

def classify_section(title: str) -> str:

    title_lower = title.lower()

    if any(word in title_lower for word in [
        "overview",
        "mission",
        "institutional role"
    ]):
        return "placement_overview"

    if any(word in title_lower for word in [
        "training",
        "employability",
        "internship"
    ]):
        return "placement_training"

    if any(word in title_lower for word in [
        "recruitment",
        "placement season"
    ]):
        return "recruitment_process"

    if any(word in title_lower for word in [
        "infrastructure",
        "facilities"
    ]):
        return "placement_facilities"

    if "contact" in title_lower:
        return "placement_contact"

    if "committee" in title_lower:
        return "placement_committee"

    if "statistic" in title_lower:
        return "placement_statistics"

    if "placement-2026" in title_lower:
        return "placement_statistics_2026"

    if "placement-2025" in title_lower:
        return "placement_statistics_2025"

    if "placement-2024" in title_lower:
        return "placement_statistics_2024"

    if "recruiter" in title_lower:
        return "placement_recruiters"

    if "testimonial" in title_lower:
        return "placement_testimonial"

    if "brochure" in title_lower:
        return "placement_brochure"

    if "quality" in title_lower or "reconciliation" in title_lower:
        return "data_quality_notes"

    if "retrieval structure" in title_lower:
        return "retrieval_guidance"

    if "source register" in title_lower:
        return "source_information"

    return "placement_general"


# ============================================================
# BATCH / YEAR DETECTION
# ============================================================

def detect_batch(text: str):

    match = re.search(
        r"(20\d{2})\s*[–-]\s*(\d{2,4})",
        text
    )

    if not match:
        return None

    start_year = match.group(1)
    end_year = match.group(2)

    if len(end_year) == 2:
        end_year = start_year[:2] + end_year

    return f"{start_year}-{end_year}"


# ============================================================
# CHUNK CREATION
# ============================================================

def create_chunk(section: dict) -> dict:

    title = section["title"]

    content = "\n".join(section["content"])

    content = clean_text(content)

    content_type = classify_section(title)

    batch = detect_batch(
        title + "\n" + content
    )

    chunk_text = (
        f"Institution: Jaypee University of Engineering "
        f"and Technology (JUET), Guna\n"
        f"Document: JUET Training and Placement Cell\n"
        f"Section: {title}\n"
    )

    if batch:
        chunk_text += f"Batch: {batch}\n"

    chunk_text += f"\n{content}"

    unique_key = (
        f"{SOURCE_NAME}|"
        f"{section['number']}|"
        f"{title}|"
        f"{content}"
    )

    chunk_id = hashlib.sha256(
        unique_key.encode("utf-8")
    ).hexdigest()

    metadata = {
        "chunk_id": chunk_id,
        "doc": SOURCE_NAME,
        "source": PDF_PATH.name,
        "section": title,
        "section_number": section["number"],
        "content_type": content_type,
        "category": "placement",
        "source_url": SOURCE_URL,
        "page_start": min(section["pages"]) if section["pages"] else 0,
        "page_end": max(section["pages"]) if section["pages"] else 0,
        "index": True
    }

    if batch:
        metadata["batch"] = batch

    return {
        "id": chunk_id,
        "text": chunk_text,
        "metadata": metadata
    }


# ============================================================
# OPTIONAL LARGE SECTION SPLITTING
# ============================================================

def split_large_chunk(chunk: dict, max_chars: int = 3500) -> list:

    text = chunk["text"]

    if len(text) <= max_chars:
        return [chunk]

    paragraphs = re.split(
        r"\n\s*\n",
        text
    )

    result = []

    current_text = ""

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        candidate = (
            current_text + "\n\n" + paragraph
        ).strip()

        if len(candidate) > max_chars and current_text:

            result.append(current_text)

            current_text = paragraph

        else:
            current_text = candidate

    if current_text:
        result.append(current_text)

    final_chunks = []

    for index, text_part in enumerate(result):

        new_id = hashlib.sha256(
            f"{chunk['id']}_{index}".encode("utf-8")
        ).hexdigest()

        metadata = chunk["metadata"].copy()

        metadata["chunk_id"] = new_id
        metadata["part"] = index + 1
        metadata["total_parts"] = len(result)

        final_chunks.append({
            "id": new_id,
            "text": text_part,
            "metadata": metadata
        })

    return final_chunks


# ============================================================
# JSONL STORAGE
# ============================================================

def save_chunks(chunks: list):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_JSONL,
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in chunks:

            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    print(
        f"\nJSONL saved successfully: {OUTPUT_JSONL}"
    )


# ============================================================
# JSONL VALIDATION
# ============================================================

def validate_chunks(chunks: list):

    if not chunks:
        raise ValueError("No chunks were generated.")

    ids = set()

    for chunk in chunks:

        if not chunk.get("id"):
            raise ValueError("Chunk ID missing.")

        if not chunk.get("text"):
            raise ValueError("Chunk text missing.")

        if not isinstance(chunk.get("metadata"), dict):
            raise ValueError("Chunk metadata invalid.")

        if chunk["id"] in ids:
            raise ValueError(
                f"Duplicate chunk ID: {chunk['id']}"
            )

        ids.add(chunk["id"])

    print("\nChunk validation successful.")

    print(f"Total chunks: {len(chunks)}")


# ============================================================
# CHROMADB INGESTION
# ============================================================

def ingest_into_chromadb(chunks: list):

    print("\nLoading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": BATCH_SIZE
        }
    )

    print("\nConnecting to existing ChromaDB...")

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

    existing_ids = set()

    all_ids = [
        chunk["id"]
        for chunk in chunks
    ]

    print("Checking duplicate IDs...")

    for start in range(0, len(all_ids), 500):

        batch_ids = all_ids[start:start + 500]

        result = vectorstore.get(
            ids=batch_ids
        )

        existing_ids.update(
            result.get("ids", [])
        )

    new_chunks = [
        chunk
        for chunk in chunks
        if chunk["id"] not in existing_ids
    ]

    print("\nIngestion summary")
    print("-" * 45)

    print("Total chunks:", len(chunks))
    print("Already present:", len(existing_ids))
    print("New chunks:", len(new_chunks))

    if not new_chunks:

        print(
            "\nAll chunks already exist. No insertion required."
        )

        return

    for start in range(0, len(new_chunks), BATCH_SIZE):

        batch = new_chunks[
            start:start + BATCH_SIZE
        ]

        vectorstore.add_texts(
            texts=[
                chunk["text"]
                for chunk in batch
            ],
            metadatas=[
                chunk["metadata"]
                for chunk in batch
            ],
            ids=[
                chunk["id"]
                for chunk in batch
            ]
        )

        inserted = min(
            start + BATCH_SIZE,
            len(new_chunks)
        )

        print(
            f"Inserted: {inserted}/{len(new_chunks)}"
        )

    print("\nIngestion completed.")

    print(
        "Total vectors in existing collection:",
        vectorstore._collection.count()
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("JUET TRAINING & PLACEMENT PDF INGESTION")
    print("=" * 60)

    print("\nStep 1: Extracting PDF text...")

    pages = extract_pdf_text(PDF_PATH)

    print("Pages extracted:", len(pages))

    print("\nStep 2: Detecting document sections...")

    sections = extract_sections(pages)

    print("Sections detected:", len(sections))

    if len(sections) < 5:
        raise ValueError(
            "Too few sections detected. "
            "Check the PDF text extraction before ingestion."
        )

    print("\nStep 3: Creating semantic chunks...")

    chunks = []

    for section in sections:

        chunk = create_chunk(section)

        split_chunks = split_large_chunk(chunk)

        chunks.extend(split_chunks)

    print("Chunks generated:", len(chunks))

    print("\nStep 4: Validating chunks...")

    validate_chunks(chunks)

    print("\nStep 5: Saving JSONL...")

    save_chunks(chunks)

    print("\nStep 6: Adding embeddings to existing ChromaDB...")

    ingest_into_chromadb(chunks)

    print("\n" + "=" * 60)
    print("ALL OPERATIONS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
