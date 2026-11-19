"""
JUET College Chatbot - Generalized Hybrid RAG Retriever
Dense Retrieval: BAAI/bge-m3 + ChromaDB
Sparse Retrieval: BM25
Fusion: Reciprocal Rank Fusion (RRF)
Reranking: BAAI/bge-reranker-base
Automatically discovers all_chunks.jsonl files inside
data/processed/juet_extraction_* directories.
Uses existing ChromaDB. Does not rebuild embeddings.
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import re
import hashlib
import time
from collections import OrderedDict  # NEW: bounded LRU retrieval cache
from pathlib import Path
from typing import Any
import torch
from rank_bm25 import BM25Plus
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
# ============================================================
# CONFIGURATION
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_DB_DIR = PROCESSED_DIR / "juet_chroma_db"
MODEL_NAME = "BAAI/bge-m3"
RERANKER_MODEL = "BAAI/bge-reranker-base"
COLLECTION_NAME = "juet_college_knowledge"
EXPECTED_DIMENSION = 1024
RRF_K = 60
RERANK_CANDIDATE_K = 40
# NEW (Retrieval quality): bounded in-memory cache of recent search results.
SEARCH_CACHE_SIZE = 128
# NEW (Retrieval quality): lightweight bilingual query-expansion lexicon.
# bge-m3 handles Hinglish semantically on the dense side; this closes the
# same gap on the lexical (BM25) side so both retrievers agree more often.
QUERY_SYNONYMS = {
    "fees": ("fee", "shulk", "charges", "payment"),
    "fee": ("fees", "shulk"),
    "shulk": ("fees", "fee"),
    "hostel": ("hostels", "accommodation", "chhatravas"),
    "chhatravas": ("hostel",),
    "holiday": ("holidays", "chhutti", "vacation"),
    "chhutti": ("holiday", "vacation"),
    "naukri": ("placement", "job"),
    "job": ("placement", "jobs"),
    "salary": ("package", "ctc"),
    "package": ("salary", "ctc"),
    "exam": ("examination", "exams"),
    "pariksha": ("exam", "examination"),
    "admission": ("admissions", "eligibility"),
    "scholarship": ("scholarships", "waiver"),
    "library": ("lrc", "books"),
    "attendance": ("attendence", "upasthiti"),
    "mess": ("food", "canteen", "dining"),
    "bus": ("transport", "transportation"),
}
# ============================================================
# RETRIEVER
# ============================================================
class JUETRetriever:
    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_DB_DIR,
        chunks_file: str | Path | None = None,
        model_name: str = MODEL_NAME,
        reranker_model: str = RERANKER_MODEL,
        collection_name: str = COLLECTION_NAME,
        device: str = "auto",
        use_reranker: bool = True,
        additional_chunks_files: tuple[str | Path, ...] | None = None,
    ):
        self.persist_directory = Path(persist_directory).resolve()
        self.collection_name = collection_name
        self.use_reranker = use_reranker
        # Discover all chunk files automatically
        self.chunk_files = self._discover_chunk_files(
            chunks_file,
            additional_chunks_files
        )
        if not self.persist_directory.exists():
            raise FileNotFoundError(
                f"ChromaDB not found: {self.persist_directory}"
            )
        if not self.chunk_files:
            raise FileNotFoundError(
                "No all_chunks.jsonl files found inside "
                f"{PROCESSED_DIR}"
            )
        # Device selection
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Use CPU."
            )
        self.device = device
        print("\n" + "=" * 70)
        print("JUET GENERALIZED HYBRID RETRIEVER")
        print("=" * 70)
        print(f"ChromaDB: {self.persist_directory}")
        print(f"Collection: {self.collection_name}")
        print(f"Device: {self.device}")
        # Load embedding model
        print(f"\nLoading embedding model: {model_name}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={
                "device": self.device
            },
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 16
            }
        )
        dimension = len(
            self.embeddings.embed_query(
                "JUET dimension verification"
            )
        )
        if dimension != EXPECTED_DIMENSION:
            raise ValueError(
                f"Expected {EXPECTED_DIMENSION} dimensions, "
                f"got {dimension}."
            )
        print(f"Embedding dimension: {dimension}")
        # Connect to existing ChromaDB
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory)
        )
        self.collection = self.vectorstore._collection
        self.collection_count = self.collection.count()
        if self.collection_count == 0:
            raise ValueError(
                "ChromaDB collection is empty."
            )
        print(
            f"Existing ChromaDB vectors: "
            f"{self.collection_count}"
        )
        # Load all BM25 documents
        print("\nLoading BM25 documents...")
        self.documents = self._load_bm25_documents()
        if not self.documents:
            raise ValueError(
                "No searchable documents found for BM25."
            )
        self._bm25_tokens = [
            self._tokenize(document["text"])
            for document in self.documents
        ]
        self._bm25_token_sets = [set(tokens) for tokens in self._bm25_tokens]
        # BM25Plus uses positive IDF values and avoids BM25Okapi's negative-IDF
        # scores suppressing otherwise relevant chunks for common query terms.
        self.bm25 = BM25Plus(self._bm25_tokens)
        self._bm25_indexed_count = sum(
            1 for document in self.documents
            if document.get("metadata", {}).get("index") is True
        )
        print(
            f"Total BM25 documents: {len(self.documents)}"
        )
        print(
            f"BM25 source files loaded: {len(self.chunk_files)}"
        )
        print(
            "BM25 indexed documents: "
            f"{sum(1 for d in self.documents if d.get('metadata', {}).get('index') is True)}"
        )
        # Load reranker
        self.reranker = None
        if self.use_reranker:
            print(
                f"\nLoading reranker: {reranker_model}"
            )
            self.reranker = CrossEncoder(
                reranker_model,
                max_length=512,
                device=self.device
            )
        # NEW: recent query-result cache (serves repeated questions in ~0 ms).
        self._search_cache: OrderedDict = OrderedDict()
        print("\nJUET Hybrid Retriever ready.")
        print("=" * 70)
    # ========================================================
    # AUTOMATIC CHUNK FILE DISCOVERY
    # ========================================================
    @staticmethod
    def _discover_chunk_files(
        chunks_file: str | Path | None = None,
        additional_chunks_files: tuple[str | Path, ...] | None = None,
    ) -> tuple[Path, ...]:
        discovered = []
        # If explicit paths are provided, use those.
        if chunks_file is not None:
            discovered.append(
                Path(chunks_file).resolve()
            )
            if additional_chunks_files:
                discovered.extend(
                    Path(path).resolve()
                    for path in additional_chunks_files
                )
        else:
            # Automatically discover every extraction folder.
            discovered = sorted(
                PROCESSED_DIR.glob(
                    "juet_extraction_*/all_chunks.jsonl"
                )
            )
            # Also include explicitly supplied extra files.
            if additional_chunks_files:
                discovered.extend(
                    Path(path).resolve()
                    for path in additional_chunks_files
                )
        # Remove duplicate paths and validate
        unique_files = []
        seen_paths = set()
        for path in discovered:
            path = path.resolve()
            if path in seen_paths:
                continue
            seen_paths.add(path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Chunks file not found: {path}"
                )
            unique_files.append(path)
        return tuple(unique_files)
    # ========================================================
    # TEXT NORMALIZATION
    # ========================================================
    @staticmethod
    def _normalize_text(text: str) -> str:
        text = str(text).lower()
        replacements = [
            ("1 ½", "1 1/2"),
            ("1½", "1 1/2"),
            ("½", "1/2"),
            ("test-1", "t1"),
            ("test 1", "t1"),
            ("t-1", "t1"),
            ("t 1", "t1"),
            ("test-2", "t2"),
            ("test 2", "t2"),
            ("t-2", "t2"),
            ("t 2", "t2"),
            ("test-3", "t3"),
            ("test 3", "t3"),
            ("t-3", "t3"),
            ("t 3", "t3"),
            ("hrs", "hours"),
            ("hr", "hours"),
        ]
        for old, new in replacements:
            text = text.replace(old, new)
        text = re.sub(
            r"(\d+)\s\\*\\\\\\*%",
            r"\1 percent",
            text
        )
        # Keep Unicode letters/digits (including Devanagari) so BM25
        # can participate in Hindi and other multilingual queries too.
        text = re.sub(
            r"[^\w₹./%]+",
            " ",
            text,
            flags=re.UNICODE
        )
        return re.sub(
            r"\s+",
            " ",
            text
        ).strip()
    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        normalized = cls._normalize_text(text)
        return re.findall(
            r"[^\W_]+|₹",
            normalized,
            flags=re.UNICODE
        )
    @classmethod
    def _duplicate_key(cls, text: str) -> str:
        normalized = cls._normalize_text(text)
        normalized = re.sub(
            r"\bcol\d+\b",
            " ",
            normalized
        )
        normalized = re.sub(
            r"\s+",
            " ",
            normalized
        )
        return normalized.strip()
    # ========================================================
    # BM25 DOCUMENT LOADING
    # ========================================================
    def _load_bm25_documents(self) -> list[dict[str, Any]]:
        documents = []
        seen_content = set()
        for chunks_path in self.chunk_files:
            print(
                f"Loading BM25 chunks: {chunks_path}"
            )
            with chunks_path.open(
                "r",
                encoding="utf-8-sig"
            ) as file:
                for line_number, line in enumerate(
                    file,
                    start=1
                ):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSONL in {chunks_path}, "
                            f"line {line_number}: {exc}"
                        ) from exc
                    chunk_id = record.get("id")
                    text = record.get("text")
                    metadata = record.get("metadata") or {}
                    if (
                        not isinstance(text, str)
                        or not text.strip()
                    ):
                        continue
                    if metadata.get("index") is not True:
                        continue
                    # Use provided ID or deterministic fallback.
                    if not chunk_id:
                        fallback_value = (
                            str(chunks_path)
                            + text
                            + json.dumps(
                                metadata,
                                sort_keys=True
                            )
                        )
                        chunk_id = hashlib.sha256(
                            fallback_value.encode("utf-8")
                        ).hexdigest()
                    chunk_id = str(chunk_id)
                    # Different extraction folders can reuse chunk IDs.
                    # Keep distinct content; cross-retriever fusion uses
                    # a normalized-content key rather than assuming IDs match.
                    # Avoid exact duplicate content.
                    content_key = self._duplicate_key(text)
                    if content_key in seen_content:
                        continue
                    seen_content.add(content_key)
                    documents.append({
                        "id": chunk_id,
                        "text": text,
                        "metadata": metadata
                    })
        return documents
    # ========================================================
    # METADATA FILTERING
    # ========================================================
    @staticmethod
    def _make_where(
        filters: dict[str, Any] | None
    ):
        conditions = [
            {"index": {"$eq": True}}
        ]
        if filters:
            for key, value in filters.items():
                if value is None:
                    continue
                if isinstance(value, (dict, list)):
                    raise ValueError(
                        f"Invalid filter value for {key}"
                    )
                conditions.append({
                    str(key): {
                        "$eq": value
                    }
                })
        if len(conditions) == 1:
            return conditions[0]
        return {
            "$and": conditions
        }
    @staticmethod
    def _metadata_matches(
        metadata: dict[str, Any],
        filters: dict[str, Any] | None
    ) -> bool:
        # Match the Chroma filter exactly: only explicitly indexed records
        # are eligible for retrieval. Missing/False are not silently admitted.
        if not filters:
            return True
        return all(
            metadata.get(key) == value
            for key, value in filters.items()
        )
    @staticmethod
    def _normalize_audience(
        audience: str | None
    ):
        if not audience:
            return None
        audience_map = {
            "student": "Students",
            "students": "Students",
            "faculty": "Faculty and Staff",
            "staff": "Faculty and Staff",
            "faculty and staff": "Faculty and Staff",
        }
        key = audience.strip().lower()
        if key not in audience_map:
            raise ValueError(
                "audience must be students or faculty."
            )
        return audience_map[key]
    @classmethod
    def _fusion_key(cls, text: str) -> str:
        """Stable cross-index key based on normalized chunk content."""
        normalized = cls._duplicate_key(text)
        return hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()

    # ========================================================
    # DENSE RETRIEVAL
    # ========================================================
    def _dense_search(
        self,
        query: str,
        candidate_k: int,
        where
    ):
        matches = self.vectorstore.similarity_search_with_score(
            query=query,
            k=min(candidate_k, self.collection_count),
            filter=where
        )
        results = []
        for doc, distance in matches:
            metadata = doc.metadata or {}
            # Chroma/LangChain document ID is preferred.
            chunk_id = (
                getattr(doc, "id", None)
                or metadata.get("chunk_id")
                or metadata.get("id")
            )
            # Deterministic fallback if ID is unavailable.
            if not chunk_id:
                fallback_value = (
                    doc.page_content
                    + json.dumps(
                        metadata,
                        sort_keys=True
                    )
                )
                chunk_id = hashlib.sha256(
                    fallback_value.encode("utf-8")
                ).hexdigest()
            results.append({
                "id": str(chunk_id),
                "text": doc.page_content,
                "metadata": metadata,
                "fusion_key": self._fusion_key(doc.page_content),
                "distance": float(distance)
            })
        return results
    # ========================================================
    # LIST-BASED RETRIEVAL (COMPANIES / RECRUITERS)
    # ========================================================
    @classmethod
    def _is_company_list_query(cls, query: str) -> bool:
        q = cls._normalize_text(query)
        tokens = set(q.split())
        company_terms = {
            "company", "companies", "recruiter", "recruiters",
            "organization", "organizations", "employer", "employers"
        }
        list_terms = {
            "all", "name", "names", "list", "which", "who", "kon", "kaun",
            "visited", "visit", "came", "come", "arrived", "aayi", "aai", "chuki",
            "top", "hiring", "recruit"
        }
        return bool(tokens & company_terms) and bool(tokens & list_terms)

    @classmethod
    def _company_name_from_chunk(cls, text: str) -> list[str]:
        """Extract numbered company names from row-style recruiter chunks."""
        names: list[str] = []
        for raw_line in str(text).splitlines():
            line = raw_line.strip()
            if not line:
                continue
            # Markdown table row: | 29 | Credentek |
            table_match = re.match(
                r"^\s*\|\s*\d+\s*\|\s*(.*?)\s*\|\s*$", line
            )
            if table_match:
                name = table_match.group(1).strip().strip(" .;")
                if name and name.lower() not in {"col2", "company", "companies", "name"}:
                    names.append(name)
                continue
            # Plain extracted row: 29 | Credentek.
            plain_match = re.match(r"^\s*\d+\s*\|\s*(.*?)\s*$", line)
            if plain_match:
                name = plain_match.group(1).strip().strip("| .;")
                if name:
                    names.append(name)
        return names

    def _collect_company_list_results(self) -> list[dict[str, Any]]:
        """Aggregate all indexed chunks belonging to recruiter-list sections."""
        groups: dict[tuple[str, str, str], dict[str, Any]] = {}
        for document in self.documents:
            metadata = document.get("metadata") or {}
            section = str(metadata.get("section", ""))
            content_type = str(metadata.get("content_type", ""))
            audience = str(metadata.get("audience", "")).lower()
            doc_name = str(metadata.get("doc", metadata.get("source", "JUET placement source")))
            section_norm = self._normalize_text(section)
            content_type_norm = self._normalize_text(content_type)

            is_top_recruiter_section = (
                "top recruiters" in section_norm
                or ("recruiter" in section_norm and "last 5 years" in section_norm)
                or audience == "recruiters"
            )
            is_recruiter_list_section = (
                "recruiter" in section_norm
                or "recruiter" in content_type_norm
            )
            if not (is_top_recruiter_section or is_recruiter_list_section):
                continue

            source = str(metadata.get("source", doc_name))
            key = (doc_name, section or "Recruiter information", source)
            if key not in groups:
                groups[key] = {
                    "doc": doc_name,
                    "section": section or "Recruiter information",
                    "source": source,
                    "chunks": [],
                    "names": [],
                    "seen_names": set(),
                    "seen_text": set(),
                    "metadata": metadata.copy(),
                }
            group = groups[key]
            chunk_text = str(document.get("text", "")).strip()
            text_key = self._duplicate_key(chunk_text)
            if text_key and text_key not in group["seen_text"]:
                group["seen_text"].add(text_key)
                group["chunks"].append(chunk_text)
            for name in self._company_name_from_chunk(chunk_text):
                name_key = self._normalize_text(name)
                if name_key and name_key not in group["seen_names"]:
                    group["seen_names"].add(name_key)
                    group["names"].append(name)

        results: list[dict[str, Any]] = []
        for group in groups.values():
            names = group["names"]
            if names:
                body = "\n".join(
                    f"{index}. {name}" for index, name in enumerate(names, start=1)
                )
                content = (
                    f"Source document: {group['doc']}\n"
                    f"Source section: {group['section']}\n"
                    f"Source file: {group['source']}\n"
                    f"Company names extracted from this source section:\n{body}"
                )
            else:
                content = (
                    f"Source document: {group['doc']}\n"
                    f"Source section: {group['section']}\n"
                    f"Source file: {group['source']}\n"
                    + "\n\n".join(group["chunks"])
                )
            metadata = group["metadata"]
            results.append({
                "id": hashlib.sha256(
                    (group["doc"] + group["section"] + group["source"]).encode("utf-8")
                ).hexdigest(),
                "text": content,
                "metadata": {
                    **metadata,
                    "doc": group["doc"],
                    "section": group["section"],
                    "source": group["source"],
                    "retrieval_mode": "company_list_aggregation",
                    "company_count": len(names),
                    "source_chunk_count": len(group["chunks"]),
                },
                "retrieval_mode": "company_list_aggregation",
                "company_count": len(names),
                "source_chunk_count": len(group["chunks"]),
                "final_score": 1.0,
            })

        results.sort(key=lambda item: (
            0 if "top recruiters" in self._normalize_text(
                str(item["metadata"].get("section", ""))
            ) else 1,
            -item.get("company_count", 0),
        ))
        return results

    # ========================================================
    # BM25 RETRIEVAL
    # ========================================================
    @staticmethod
    def _detect_query_intent(query: str) -> str | None:
        q = JUETRetriever._normalize_text(query)
        faculty_patterns = (
            "who teaches", "who teach", "teacher of", "faculty for",
            "faculty teaches", "who is teaching", "which professor",
            "name of the faculty", "who handles", "who takes",
            "who teaches the subject"
        )
        if any(pattern in q for pattern in faculty_patterns):
            return "faculty"
        if any(term in q for term in (
            "faculty", "professor", "teacher", "instructor", "teaching staff"
        )):
            return "faculty"
        return None

    @classmethod
    def _expanded_bm25_query_tokens(cls, query: str) -> list[str]:
        tokens = cls._tokenize(query)
        if cls._detect_query_intent(query) == "faculty":
            tokens.extend(cls._tokenize(
                "faculty professor teacher instructor teaching teaches "
                "teaching subject faculty member department"
            ))
        # OLD: return list(dict.fromkeys(tokens))
        # NEW: bilingual synonym expansion so Hinglish/Hindi query words also
        # match English-language chunks lexically (and vice versa).
        expanded = []
        for token in tokens:
            expanded.append(token)
            expanded.extend(QUERY_SYNONYMS.get(token, ()))
        return list(dict.fromkeys(expanded))

    @classmethod
    def _intent_relevance_bonus(
        cls,
        query: str,
        result: dict[str, Any]
    ) -> float:
        if cls._detect_query_intent(query) != "faculty":
            return 0.0

        metadata = result.get("metadata") or {}
        text = cls._normalize_text(result.get("text", ""))
        section = cls._normalize_text(str(metadata.get("section", "")))
        document = cls._normalize_text(str(metadata.get("doc", "")))
        combined = f"{document} {section} {text}"

        bonus = 0.0
        if "faculty member" in combined or "faculty directory" in combined:
            bonus += 0.22
        if "teaching subject" in combined or "teaches" in combined:
            bonus += 0.18
        if any(term in combined for term in (
            "professor", "assistant professor", "associate professor"
        )):
            bonus += 0.10

        query_tokens = set(cls._tokenize(query))
        content_tokens = set(cls._tokenize(text))
        if {"machine", "learning"}.issubset(query_tokens & content_tokens):
            bonus += 0.12
        return bonus

    def _bm25_search(
        self,
        query: str,
        candidate_k: int,
        filters: dict[str, Any] | None,
    ):
        """Retrieve lexical candidates using BM25Plus.

        BM25Okapi can assign negative IDF to common terms. Filtering with
        score > 0 can then discard valid documents. BM25Plus has positive IDF;
        we additionally require a real token overlap so its baseline score
        never promotes documents that do not contain query terms.
        """
        query_tokens = self._expanded_bm25_query_tokens(query)
        if not query_tokens or candidate_k <= 0:
            return []

        scores = np.asarray(
            self.bm25.get_scores(query_tokens),
            dtype=np.float32
        )
        eligible_indices = [
            index
            for index, document in enumerate(self.documents)
            if self._metadata_matches(document["metadata"], filters)
            and bool(self._bm25_token_sets[index].intersection(query_tokens))
        ]
        if not eligible_indices:
            return []

        eligible_scores = scores[eligible_indices]
        take = min(int(candidate_k), len(eligible_indices))
        if take < len(eligible_indices):
            selected_positions = np.argpartition(eligible_scores, -take)[-take:]
        else:
            selected_positions = np.arange(len(eligible_indices))
        selected_positions = selected_positions[
            np.argsort(eligible_scores[selected_positions])[::-1]
        ]

        results = []
        for position in selected_positions:
            index = eligible_indices[int(position)]
            document = self.documents[index]
            results.append({
                "id": document["id"],
                "text": document["text"],
                "metadata": document["metadata"],
                "fusion_key": self._fusion_key(document["text"]),
                "bm25_score": float(scores[index]),
            })
        return results
    # ========================================================
    # RECIPROCAL RANK FUSION
    # ========================================================
    @staticmethod
    def _rrf_fusion(
        dense_results,
        bm25_results
    ):
        combined = {}
        for ranking, results in (
            ("dense", dense_results),
            ("bm25", bm25_results)
        ):
            for rank, result in enumerate(
                results,
                start=1
            ):
                chunk_id = result.get("id")
                fusion_key = result.get("fusion_key") or chunk_id
                if not fusion_key:
                    continue
                if fusion_key not in combined:
                    combined[fusion_key] = {
                        **result,
                        "id": str(chunk_id or fusion_key),
                        "fusion_key": fusion_key,
                        "rrf_score": 0.0,
                        "dense_rank": None,
                        "bm25_rank": None
                    }
                combined[fusion_key]["rrf_score"] += (
                    1.0 / (RRF_K + rank)
                )
                combined[fusion_key][
                    f"{ranking}_rank"
                ] = rank
                if "distance" in result:
                    combined[fusion_key]["distance"] = (
                        result["distance"]
                    )
                if "bm25_score" in result:
                    combined[fusion_key]["bm25_score"] = (
                        result["bm25_score"]
                    )
        return sorted(
            combined.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )
    # ========================================================
    # TABLE RELEVANCE
    # ========================================================
    @staticmethod
    def _query_exam(query: str) -> str | None:
        normalized = JUETRetriever._normalize_text(
            query
        )
        match = re.search(
            r"\bt([123])\b",
            normalized
        )
        return (
            f"t{match.group(1)}"
            if match
            else None
        )
    @classmethod
    def _table_relevance_bonus(
        cls,
        query: str,
        result: dict[str, Any]
    ) -> float:
        q = cls._normalize_text(query)
        text = cls._normalize_text(
            result.get("text", "")
        )
        section = cls._normalize_text(
            str(
                result.get("metadata", {}).get(
                    "section", ""
                )
            )
        )
        combined = f"{section} {text}"
        exam = cls._query_exam(query)
        if not exam:
            return 0.0
        asks_weightage = any(
            term in q
            for term in (
                "weightage",
                "percentage",
                "marks",
                "mark"
            )
        )
        asks_duration = any(
            term in q
            for term in (
                "duration",
                "long",
                "hours",
                "time"
            )
        )
        asks_mandatory = any(
            term in q
            for term in (
                "mandatory",
                "compulsory",
                "must appear",
                "appear"
            )
        )
        bonus = 0.0
        original_text = result.get("text", "")
        is_table = (
            "percentage of marks" in combined
            or "duration in hours" in combined
            or (
                "|" in original_text
                and exam in combined
            )
            or (
                "col1" in original_text.lower()
                and exam in combined
            )
        )
        if is_table and exam in combined:
            bonus += 0.08
        if (
            asks_weightage
            and exam in combined
            and (
                "percentage of marks" in combined
                or "weightage" in combined
            )
        ):
            bonus += 0.20
        if (
            asks_duration
            and exam in combined
            and (
                "duration in hours" in combined
                or "duration" in combined
            )
        ):
            bonus += 0.20
        if (
            asks_mandatory
            and exam in combined
            and (
                "mandatory" in combined
                or "compulsory" in combined
            )
        ):
            bonus += 0.08
        return bonus
    # ========================================================
    # GENERAL EXACT MATCH BONUS
    # ========================================================
    @classmethod
    def _general_exact_match_bonus(
        cls,
        query: str,
        result: dict[str, Any]
    ) -> float:
        query_tokens = set(
            cls._tokenize(query)
        )
        text_tokens = set(
            cls._tokenize(
                result.get("text", "")
            )
        )
        if not query_tokens:
            return 0.0
        overlap = (
            len(query_tokens & text_tokens)
            / len(query_tokens)
        )
        return min(overlap, 1.0) * 0.015
    # ========================================================
    # CROSS ENCODER RERANKING
    # ========================================================
    def _rerank(
        self,
        query: str,
        results: list[dict[str, Any]]
    ):
        if not results:
            return results
        if self.reranker:
            pairs = []
            for result in results:
                metadata = result.get("metadata") or {}
                context = (
                    f"Document: {metadata.get('doc', '')}\n"
                    f"Section: {metadata.get('section', '')}\n"
                    f"Content: {result.get('text', '')}"
                )
                pairs.append([query, context])
            scores = self.reranker.predict(
                pairs,
                batch_size=16,
                show_progress_bar=False
            )
            for result, score in zip(
                results,
                scores
            ):
                result["reranker_score"] = float(score)
        else:
            for result in results:
                result["reranker_score"] = (
                    result.get("rrf_score", 0.0)
                )
        for result in results:
            table_bonus = self._table_relevance_bonus(
                query,
                result
            )
            lexical_bonus = self._general_exact_match_bonus(
                query,
                result
            )
            intent_bonus = self._intent_relevance_bonus(query, result)
            result["table_bonus"] = table_bonus
            result["intent_bonus"] = intent_bonus
            result["final_score"] = (
                result["reranker_score"]
                + table_bonus
                + lexical_bonus
                + intent_bonus
            )
        return sorted(
            results,
            key=lambda item: item["final_score"],
            reverse=True
        )
    # ========================================================
    # DEDUPLICATION
    # ========================================================
    @staticmethod
    def _deduplicate(
        results: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        unique = []
        seen_text = set()
        seen_holidays = {}
        for result in results:
            metadata = result.get(
                "metadata", {}
            )
            text_key = JUETRetriever._duplicate_key(
                result.get("text", "")
            )
            if not text_key or text_key in seen_text:
                continue
            if (
                metadata.get("doc_type") == "academic_calendar"
                and metadata.get("calendar_category") == "holidays"
            ):
                holiday_key = (
                    metadata.get("semester"),
                    metadata.get("event"),
                    metadata.get("date_text")
                )
                if holiday_key in seen_holidays:
                    old_index = seen_holidays[
                        holiday_key
                    ]
                    old_audience = str(
                        unique[old_index]
                        .get("metadata", {})
                        .get("audience", "")
                    ).lower()
                    new_audience = str(
                        metadata.get("audience", "")
                    ).lower()
                    if (
                        "students" in new_audience
                        and "students" not in old_audience
                    ):
                        unique[old_index] = result
                        seen_text.add(text_key)
                    continue
                seen_holidays[holiday_key] = len(unique)
            seen_text.add(text_key)
            unique.append(result)
        return unique
    # ========================================================
    # MAIN SEARCH
    # ========================================================
    def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, Any] | None = None,
        audience: str | None = None,
        deduplicate: bool = True,
        candidate_k: int = 80
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "query must be a non-empty string."
            )
        if k < 1:
            raise ValueError(
                "k must be at least 1."
            )
        if candidate_k < k:
            candidate_k = k
        filters = dict(filters or {})
        normalized_audience = self._normalize_audience(
            audience
        )
        if normalized_audience:
            filters["audience"] = normalized_audience
        where = self._make_where(filters)
        query = query.strip()

        # NEW (Retrieval quality): serve recent identical queries from the
        # bounded in-memory LRU cache. Repeated FAQ-style questions skip the
        # full dense+BM25+rerank pipeline entirely.
        cache_key = (
            query.lower(),
            k,
            tuple(sorted(filters.items())),
            deduplicate,
            candidate_k,
        )
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            self._search_cache.move_to_end(cache_key)
            print(f"[cache] retrieval cache hit: {query[:60]!r}")
            return [dict(item) for item in cached]

        # Explicit company/recruiter list questions require complete source
        # sections, not only the generic semantic top-k candidate window.
        if self._is_company_list_query(query) and not filters and not audience:
            list_results = self._collect_company_list_results()
            if list_results:
                print("\n========== LIST RETRIEVAL ==========")
                print(f"Query: {query}")
                print(f"Aggregated recruiter sources: {len(list_results)}")
                for item in list_results:
                    print(
                        f"  - {item['metadata'].get('section')}: "
                        f"{item.get('company_count', 0)} names from "
                        f"{item.get('source_chunk_count', 0)} chunks"
                    )
                print("===================================\n")
                return list_results[:max(1, k)]

        timings = {}
        total_start = time.perf_counter()
        # Dense retrieval
        start = time.perf_counter()
        dense_results = self._dense_search(
            query,
            candidate_k,
            where
        )
        timings["dense_search"] = (
            time.perf_counter() - start
        ) * 1000
        # Sparse retrieval
        start = time.perf_counter()
        bm25_results = self._bm25_search(
            query,
            candidate_k,
            filters
        )
        timings["bm25_search"] = (
            time.perf_counter() - start
        ) * 1000
        # Fusion
        start = time.perf_counter()
        fused_results = self._rrf_fusion(
            dense_results,
            bm25_results
        )
        timings["rrf_fusion"] = (
            time.perf_counter() - start
        ) * 1000
        # Deduplication
        start = time.perf_counter()
        if deduplicate:
            fused_results = self._deduplicate(
                fused_results
            )
        timings["deduplication"] = (
            time.perf_counter() - start
        ) * 1000
        # Reranking
        start = time.perf_counter()
        # Retrieve broadly, but keep the expensive CrossEncoder pool bounded.
        rerank_pool = fused_results[:min(candidate_k, RERANK_CANDIDATE_K)]
        reranked_results = self._rerank(
            query,
            rerank_pool
        )
        timings["reranking"] = (
            time.perf_counter() - start
        ) * 1000
        timings["total_retrieval"] = (
            time.perf_counter() - total_start
        ) * 1000
        print("\n========== RETRIEVAL LATENCY ==========")
        print(f"Query: {query}")
        print(f"Dense Search: {timings['dense_search']:.2f} ms")
        print(f"BM25 Search: {timings['bm25_search']:.2f} ms")
        print(f"Dense candidates: {len(dense_results)}")
        print(f"BM25 candidates: {len(bm25_results)}")
        print(f"RRF Fusion: {timings['rrf_fusion']:.2f} ms")
        print(f"Deduplication: {timings['deduplication']:.2f} ms")
        print(f"CrossEncoder Reranking: {timings['reranking']:.2f} ms")
        print(f"Total Retrieval: {timings['total_retrieval']:.2f} ms")
        print("=======================================\n")
        # OLD: return reranked_results[:k]
        final_results = reranked_results[:k]
        # NEW: remember the result (bounded LRU, evicts oldest entry).
        self._search_cache[cache_key] = [dict(item) for item in final_results]
        if len(self._search_cache) > SEARCH_CACHE_SIZE:
            self._search_cache.popitem(last=False)
        return final_results
    def search_by_semester(
        self,
        query: str,
        semester: str,
        k: int = 5,
        calendar_category: str | None = None,
        audience: str | None = None
    ):
        semester = semester.strip().lower()
        if semester not in {"odd", "even"}:
            raise ValueError(
                "semester must be odd or even."
            )
        filters = {
            "doc_type": "academic_calendar",
            "semester": semester
        }
        if calendar_category:
            filters["calendar_category"] = (
                calendar_category
            )
        return self.search(
            query=query,
            k=k,
            filters=filters,
            audience=audience
        )
# ============================================================
# COMMAND LINE TESTING
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Test JUET Generalized Hybrid RAG Retriever."
    )
    parser.add_argument(
        "--query",
        default="What is the minimum attendance required at JUET?"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=80
    )
    parser.add_argument(
        "--semester",
        choices=["odd", "even"]
    )
    parser.add_argument(
        "--category"
    )
    parser.add_argument(
        "--audience",
        choices=["students", "faculty"]
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto"
    )
    parser.add_argument(
        "--no-reranker",
        action="store_true"
    )
    args = parser.parse_args()
    retriever = JUETRetriever(
        device=args.device,
        use_reranker=not args.no_reranker
    )
    if args.semester:
        results = retriever.search_by_semester(
            query=args.query,
            semester=args.semester,
            k=args.k,
            calendar_category=args.category,
            audience=args.audience
        )
    else:
        results = retriever.search(
            query=args.query,
            k=args.k,
            audience=args.audience,
            candidate_k=args.candidate_k
        )
    print("\n" + "=" * 75)
    print("JUET HYBRID RETRIEVAL RESULTS")
    print("=" * 75)
    print("Collection:", COLLECTION_NAME)
    print("Stored vectors:", retriever.collection_count)
    print("BM25 documents:", len(retriever.documents))
    print("Loaded chunk files:")
    for path in retriever.chunk_files:
        print("  ", path)
    print("Device:", retriever.device)
    print("Reranker:", retriever.use_reranker)
    print("Query:", args.query)
    print("Returned:", len(results))
    for rank, result in enumerate(
        results,
        start=1
    ):
        metadata = result["metadata"]
        print("\n" + "-" * 75)
        print(f"Rank: {rank}")
        print(
            f"Final score: "
            f"{result.get('final_score', 0):.6f}"
        )
        print(
            f"RRF score: "
            f"{result.get('rrf_score', 0):.6f}"
        )
        print(
            f"Dense rank: "
            f"{result.get('dense_rank')}"
        )
        print(
            f"BM25 rank: "
            f"{result.get('bm25_rank')}"
        )
        if "reranker_score" in result:
            print(
                f"Reranker score: "
                f"{result['reranker_score']:.6f}"
            )
        if "table_bonus" in result:
            print(
                f"Table bonus: "
                f"{result['table_bonus']:.6f}"
            )
        if "intent_bonus" in result:
            print(
                f"Intent bonus: "
                f"{result['intent_bonus']:.6f}"
            )
        if "intent_bonus" in result:
            print(
                f"Intent bonus: "
                f"{result['intent_bonus']:.6f}"
            )
        if "distance" in result:
            print(
                f"Dense distance: "
                f"{result['distance']:.6f}"
            )
        if "bm25_score" in result:
            print(
                f"BM25 score: "
                f"{result['bm25_score']:.6f}"
            )
        if "bm25_score" in result:
            print(
                f"BM25 score: "
                f"{result['bm25_score']:.6f}"
            )
        print("Document:", metadata.get("doc"))
        print("Section:", metadata.get("section"))
        print("Page:", metadata.get("page_start"))
        print("Question number:", metadata.get("question_number"))
        print("Audience:", metadata.get("audience"))
        print("Content:")
        print(result["text"])
# ============================================================
# RETRIEVER FACTORY
# ============================================================
def get_retriever(
    device: str = "auto",
    use_reranker: bool = True
) -> JUETRetriever:
    return JUETRetriever(
        device=device,
        use_reranker=use_reranker
    )
if __name__ == "__main__":
    main()
