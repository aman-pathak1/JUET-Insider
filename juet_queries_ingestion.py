
import json
import hashlib
import re
from pathlib import Path

import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PDF_PATH = Path("data/raw/JUET_Approved_Question_Bank_Q1_to_Q45.pdf")
OUTPUT_DIR = Path("data/processed/juet_extraction_queries")
CHROMA_DIR = "data/processed/juet_chroma_db"
COLLECTION_NAME = "juet_college_knowledge"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Extract PDF text
pdf = fitz.open(PDF_PATH)
full_text = "\n".join(page.get_text("text") for page in pdf)

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""]
)

chunks = splitter.split_text(full_text)

# Save chunks as JSONL
jsonl_path = OUTPUT_DIR / "all_chunks.jsonl"

documents = []

with jsonl_path.open("w", encoding="utf-8") as f:
    for i, chunk in enumerate(chunks):
        record = {
            "chunk_id": f"juet_query_{i}",
            "text": chunk,
            "metadata": {
                "source": PDF_PATH.name,
                "document_type": "query_bank",
                "chunk_index": i
            }
        }

        f.write(json.dumps(record, ensure_ascii=False) + "\n")

        documents.append(
            Document(
                page_content=chunk,
                metadata=record["metadata"]
            )
        )

# Generate embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# Connect to existing ChromaDB collection
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings
)

# Stable IDs prevent duplicate insertion on reruns
ids = [
    hashlib.md5(
        f"{PDF_PATH.name}_{i}_{chunk}".encode("utf-8")
    ).hexdigest()
    for i, chunk in enumerate(chunks)
]

vectorstore.add_documents(documents=documents, ids=ids)

print(f"PDF processed: {PDF_PATH.name}")
print(f"Total chunks: {len(chunks)}")
print(f"JSONL saved: {jsonl_path}")
print(f"ChromaDB collection: {COLLECTION_NAME}")
print("Embedding insertion completed.")
