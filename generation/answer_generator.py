import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.retriever import JUETRetriever
from generation.llm import JUETLLM
from generation.prompts import create_rag_prompt


class JUETAnswerGenerator:
    """Retrieval and answer-generation pipeline for the JUET knowledge base."""

    HOLIDAY_WORDS = (
        "holiday", "holidays", "chhutti", "chhuttiyan", "vacation",
        "diwali", "deepawali", "festival", "semester break",
        "winter break", "summer break", "christmas break", "eid",
        "holi", "छुट्टी", "अवकाश",
    )
    SCHEDULE_WORDS = (
        "semester start", "semester begins", "commencement",
        "classes start", "registration", "academic schedule",
        "academic calendar", "exam date", "examination date",
        "semester dates", "exam schedule", "exam timetable",
        "class schedule", "academic session", "परीक्षा की तारीख",
        "सेमेस्टर कब शुरू",
    )
    PLACEMENT_TERMS = (
        "placement", "placements", "recruiter", "recruiters",
        "company", "companies", "hiring", "package", "ctc", "salary",
        "job opportunity", "job opportunities", "campus drive",
        "campus recruitment", "placed students", "highest package",
        "average package", "placement percentage", "placement statistics",
        "placement record", "internship", "internships", "offer", "offers",
        "placement cell", "नौकरी", "प्लेसमेंट", "कंपनी",
    )
    AUDIENCE_ALIASES = {
        "student": "students",
        "students": "students",
        "faculty": "faculty",
        "staff": "faculty",
        "teacher": "faculty",
        "teachers": "faculty",
    }
    AUDIENCE_FILTERS = {
        "students": {
            "students", "not specified", "ug & pg except first year",
        },
        "faculty": {
            "faculty and staff", "faculty", "not specified",
        },
    }

    def __init__(
        self,
        top_k: int = 5,
        retriever: Optional[JUETRetriever] = None,
        llm: Optional[JUETLLM] = None,
    ):
        # Optional dependency injection lets workflow.py reuse the same
        # retriever/LLM instances instead of accidentally constructing extras.
        self.retriever = retriever if retriever is not None else JUETRetriever()
        self.llm = llm if llm is not None else JUETLLM()
        self.top_k = max(1, int(top_k))

    @staticmethod
    def normalize_text(text: Any) -> str:
        text = str(text).lower()
        text = re.sub(r"[^\w\s.-]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def get_metadata(doc: Dict[str, Any]) -> Dict[str, Any]:
        metadata = doc.get("metadata", {})
        return metadata if isinstance(metadata, dict) else {}

    @staticmethod
    def get_source_name(metadata: Dict[str, Any]) -> str:
        return Path(str(metadata.get("doc", "Unknown document"))).name

    @staticmethod
    def get_page(metadata: Dict[str, Any]) -> Any:
        return metadata.get("page_start", metadata.get("source_page", "N/A"))

    @staticmethod
    def get_section(metadata: Dict[str, Any]) -> Any:
        return metadata.get(
            "section",
            metadata.get("section_title", "Not specified"),
        )

    def detect_category(self, question: str) -> Optional[str]:
        q = self.normalize_text(question)
        if any(word in q for word in self.HOLIDAY_WORDS):
            return "holidays"
        if any(word in q for word in self.SCHEDULE_WORDS):
            return "academic_schedule"
        return None

    @staticmethod
    def is_placement_query(question: str) -> bool:
        q = JUETAnswerGenerator.normalize_text(question)
        return any(term in q for term in JUETAnswerGenerator.PLACEMENT_TERMS)

    @classmethod
    def normalize_audience(cls, audience: Optional[str]) -> Optional[str]:
        if not audience:
            return None
        return cls.AUDIENCE_ALIASES.get(str(audience).strip().lower())

    def filter_category(
        self,
        documents: List[Dict[str, Any]],
        category: Optional[str],
    ) -> List[Dict[str, Any]]:
        if not category:
            return documents

        allowed = (
            {"holidays", "vacations"}
            if category == "holidays"
            else {"academic_schedule"}
        )
        filtered = []
        metadata_available = False

        for doc in documents:
            doc_category = str(
                self.get_metadata(doc).get("calendar_category", "")
            ).strip().lower()
            if doc_category:
                metadata_available = True
            if doc_category in allowed:
                filtered.append(doc)

        if filtered:
            return filtered
        return [] if metadata_available else documents

    def filter_audience(
        self,
        documents: List[Dict[str, Any]],
        audience: Optional[str],
    ) -> List[Dict[str, Any]]:
        if not audience:
            return documents

        allowed_values = self.AUDIENCE_FILTERS.get(audience)
        if not allowed_values:
            return documents

        filtered = []
        for doc in documents:
            doc_audience = str(
                self.get_metadata(doc).get("audience", "")
            ).strip().lower()
            if doc_audience in allowed_values:
                filtered.append(doc)

        # Keep the original fallback: if metadata filtering would remove
        # every result, retain retrieval results rather than returning nothing.
        return filtered if filtered else documents

    @classmethod
    def remove_duplicate_documents(
        cls,
        documents: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        unique_documents = []
        seen = set()

        for doc in documents:
            metadata = cls.get_metadata(doc)
            text = str(doc.get("text", "")).strip()
            if not text:
                continue

            chunk_id = metadata.get("chunk_id") or metadata.get("id")
            if chunk_id:
                key = ("id", str(chunk_id))
            else:
                key = (
                    str(metadata.get("doc", "")),
                    str(metadata.get("page_start", "")),
                    cls.normalize_text(text),
                )

            if key in seen:
                continue
            seen.add(key)
            unique_documents.append(doc)

        return unique_documents

    # ------------------------------------------------------------------
    # NEW (Retrieval quality): relative-confidence filtering.
    # bge-reranker scores are unbounded logits, so a fixed absolute
    # threshold is brittle. Instead we drop candidates that score far
    # below the best match, which keeps weakly related chunks out of the
    # final context window and reduces hallucination pressure on the LLM.
    # ------------------------------------------------------------------
    @staticmethod
    def filter_low_confidence(
        documents: List[Dict[str, Any]],
        relative_gap: float = 4.0,
        min_keep: int = 3,
    ) -> List[Dict[str, Any]]:
        scores = [
            doc.get("final_score")
            for doc in documents
            if isinstance(doc.get("final_score"), (int, float))
        ]
        if not scores:
            return documents
        top_score = max(scores)
        kept = [
            doc
            for doc in documents
            if not isinstance(doc.get("final_score"), (int, float))
            or doc["final_score"] >= top_score - relative_gap
        ]
        if len(kept) < min(min_keep, len(documents)):
            return documents[: max(min_keep, len(kept))]
        return kept

    def get_source_key(self, metadata: Dict[str, Any]) -> Tuple[str, str, str]:
        return (
            self.get_source_name(metadata).lower(),
            str(self.get_page(metadata)).lower(),
            str(self.get_section(metadata)).lower(),
        )

    def group_documents_by_source(
        self,
        documents: List[Dict[str, Any]],
        max_sources: Optional[int] = None,
    ) -> OrderedDict:
        grouped_sources = OrderedDict()

        for doc in documents:
            metadata = self.get_metadata(doc)
            content = str(doc.get("text", "")).strip()
            if not content:
                continue

            source_key = self.get_source_key(metadata)
            if source_key not in grouped_sources:
                if max_sources is not None and len(grouped_sources) >= max_sources:
                    continue
                grouped_sources[source_key] = {
                    "metadata": metadata,
                    "chunks": [],
                    "seen_chunks": set(),
                }

            source_data = grouped_sources[source_key]
            normalized_content = self.normalize_text(content)
            if normalized_content in source_data["seen_chunks"]:
                continue

            source_data["seen_chunks"].add(normalized_content)
            source_data["chunks"].append(content)

        return grouped_sources

    def build_context(self, grouped_sources: OrderedDict) -> str:
        context_parts = []

        for source_id, source_data in enumerate(
            grouped_sources.values(), start=1
        ):
            metadata = source_data["metadata"]
            content = "\n\n".join(source_data["chunks"])
            context_parts.append(
                f"[Source {source_id}]\n"
                f"Document: {self.get_source_name(metadata)}\n"
                f"Section: {self.get_section(metadata)}\n"
                f"Page: {self.get_page(metadata)}\n"
                f"Academic Year: {metadata.get('academic_year', 'Not specified')}\n"
                f"Content:\n{content}"
            )

        return "\n\n".join(context_parts)

    def build_sources(self, grouped_sources: OrderedDict) -> List[Dict[str, Any]]:
        sources = []

        for source_id, source_data in enumerate(
            grouped_sources.values(), start=1
        ):
            metadata = source_data["metadata"]
            sources.append(
                {
                    "source_id": source_id,
                    "document": self.get_source_name(metadata),
                    "section": self.get_section(metadata),
                    "page": self.get_page(metadata),
                    "academic_year": metadata.get(
                        "academic_year", "Not specified"
                    ),
                    "audience": metadata.get("audience", "Not specified"),
                    "semester": metadata.get("semester", "Not specified"),
                    "doc_type": metadata.get("doc_type", "Not specified"),
                }
            )

        return sources

    @staticmethod
    def create_error_response(question: str, message: str) -> Dict[str, Any]:
        return {
            "question": question,
            "answer": message,
            "sources": [],
        }

    def prepare_retrieval(
        self,
        question: str,
        semester: Optional[str] = None,
        audience: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run retrieval and prepare context exactly once.

        This method is also the shared integration point for workflow.py:
        the graph can reuse the same retrieval/filter/context pipeline instead
        of maintaining a second copy of this logic.
        """
        question = str(question).strip()
        if not question:
            return {
                "question": question,
                "documents": [],
                "grouped_sources": OrderedDict(),
                "context": "",
                "sources": [],
                "error": "Please enter a question about JUET.",
            }

        placement_query = self.is_placement_query(question)
        category = self.detect_category(question)
        audience = self.normalize_audience(audience)

        filters = {}
        if (
            semester in ("odd", "even")
            and (
                category == "academic_schedule"
                or "calendar" in question.lower()
            )
        ):
            filters["doc_type"] = "academic_calendar"
            filters["semester"] = semester

        # Preserve the current retrieval depth to avoid silently reducing recall.
        retrieval_multiplier = 10 if placement_query else 5
        retrieval_k = self.top_k * retrieval_multiplier

        documents = self.retriever.search(
            query=question,
            k=retrieval_k,
            filters=filters or None,
        )

        if not documents:
            return {
                "question": question,
                "documents": [],
                "grouped_sources": OrderedDict(),
                "context": "",
                "sources": [],
                "error": (
                    "I couldn't find relevant information in the available "
                    "JUET documents for this question. Try rephrasing your question."
                ),
            }

        documents = self.filter_category(documents, category)
        if not placement_query:
            documents = self.filter_audience(documents, audience)

        documents = self.remove_duplicate_documents(documents)
        # NEW (Retrieval quality): drop low-confidence chunks before the
        # context window is built, instead of letting the top-k window
        # carry weakly related material into the prompt.
        documents = self.filter_low_confidence(documents)
        if not documents:
            error = (
                "The available JUET documents do not contain relevant "
                "information for this specific query."
            )
            return {
                "question": question,
                "documents": [],
                "grouped_sources": OrderedDict(),
                "context": "",
                "sources": [],
                "error": error,
            }

        # Only the first top_k source locations can enter the final context.
        # Avoid normalizing/grouping lower-ranked source locations unnecessarily.
        grouped_sources = self.group_documents_by_source(
            documents,
            max_sources=self.top_k,
        )
        if not grouped_sources:
            error = (
                "The retrieved JUET documents do not contain usable text "
                "for answering this question."
            )
            return {
                "question": question,
                "documents": documents,
                "grouped_sources": OrderedDict(),
                "context": "",
                "sources": [],
                "error": error,
            }

        context = self.build_context(grouped_sources)
        if not context.strip():
            error = (
                "The retrieved JUET documents do not contain usable text "
                "for answering this question."
            )
            return {
                "question": question,
                "documents": documents,
                "grouped_sources": grouped_sources,
                "context": "",
                "sources": [],
                "error": error,
            }

        return {
            "question": question,
            "documents": documents,
            "grouped_sources": grouped_sources,
            "context": context,
            "sources": self.build_sources(grouped_sources),
            "error": None,
        }

    def generate_answer(
        self,
        question: str,
        semester: Optional[str] = None,
        audience: Optional[str] = None,
    ) -> Dict[str, Any]:
        prepared = self.prepare_retrieval(
            question=question,
            semester=semester,
            audience=audience,
        )

        if prepared["error"]:
            return self.create_error_response(
                prepared["question"],
                prepared["error"],
            )

        prompt = create_rag_prompt(
            context=prepared["context"],
            question=prepared["question"],
        )
        answer = self.llm.generate(prompt=prompt, max_tokens=1200)

        if not answer or not str(answer).strip():
            answer = (
                "I couldn't generate an answer from the available "
                "JUET information. Please try rephrasing your question."
            )

        return {
            "question": prepared["question"],
            "answer": str(answer).strip(),
            "sources": prepared["sources"],
        }


if __name__ == "__main__":
    generator = JUETAnswerGenerator(top_k=5)

    print("\n" + "=" * 60)
    print("JUET COLLEGE ASSISTANT")
    print("=" * 60)
    print("Ask anything about JUET.")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit"):
            print("Chatbot stopped.")
            break
        if not question:
            continue

        semester = None
        audience = None

        if (
            generator.detect_category(question) == "academic_schedule"
            or "calendar" in question.lower()
        ):
            while True:
                semester_input = input(
                    "Semester (odd/even/none): "
                ).strip().lower()
                if semester_input in ("odd", "even", "none", ""):
                    break
                print("Enter odd, even or none.")

            if semester_input in ("odd", "even"):
                semester = semester_input

        if not generator.is_placement_query(question):
            while True:
                audience_input = input(
                    "Audience (students/faculty/none): "
                ).strip().lower()
                if audience_input in (
                    "students", "student", "faculty", "staff", "none", ""
                ):
                    break
                print("Enter students, faculty or none.")

            audience = generator.normalize_audience(audience_input)

        result = generator.generate_answer(
            question=question,
            semester=semester,
            audience=audience,
        )

        print("\n" + "=" * 60)
        print("JUET ASSISTANT")
        print("=" * 60)
        print("\n" + result["answer"])

        if result["sources"]:
            print("\n" + "-" * 60)
            print("REFERENCES")
            print("-" * 60)
            for source in result["sources"]:
                print(
                    f"\n[Source {source['source_id']}] "
                    f"{source['document']}"
                )
                print(f"Section: {source['section']}")
                print(f"Page: {source['page']}")
                print(f"Academic Year: {source['academic_year']}")
                print(f"Audience: {source['audience']}")
                print(f"Semester: {source['semester']}")
                print(f"Document Type: {source['doc_type']}")
        else:
            print("\nNo references available.")
