
import json
from typing import Any


JUET_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_juet_knowledge",
        "description": (
            "Search the official JUET college knowledge base for verified "
            "information about admissions, academics, courses, faculty, "
            "placements, fees, hostels, facilities, academic calendars, "
            "rules, and other JUET-related topics. Use this tool whenever "
            "the answer requires specific JUET information. Do not guess "
            "dates, names, numbers, fees, or policies."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A clear, focused search query describing the "
                        "JUET information required."
                    ),
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def search_juet_knowledge(
    query: str,
    retriever: Any,
    k: int = 8,
) -> str:
    """
    Search the existing JUET retriever and return source-grounded results.

    The retriever is injected by the workflow. This function does not
    create another embedding model or ChromaDB connection.
    """
    if not isinstance(query, str) or not query.strip():
        return json.dumps(
            {"error": "Search query cannot be empty.", "results": []},
            ensure_ascii=False,
        )

    try:
        results = retriever.search(
            query=query.strip(),
            k=k,
        )

        formatted_results = []

        for index, result in enumerate(results, start=1):
            metadata = result.get("metadata") or {}

            formatted_results.append(
                {
                    "rank": index,
                    "text": result.get("text", ""),
                    "source": metadata.get("doc")
                    or metadata.get("source")
                    or "Unknown source",
                    "section": metadata.get("section"),
                    "page": metadata.get("page"),
                    "doc_type": metadata.get("doc_type"),
                    "semester": metadata.get("semester"),
                    "audience": metadata.get("audience"),
                    "chunk_id": result.get("id"),
                }
            )

        return json.dumps(
            {
                "query": query.strip(),
                "result_count": len(formatted_results),
                "results": formatted_results,
            },
            ensure_ascii=False,
            default=str,
        )

    except Exception as error:
        return json.dumps(
            {
                "error": f"JUET knowledge search failed: {str(error)}",
                "results": [],
            },
            ensure_ascii=False,
        )


def execute_juet_tool(
    tool_name: str,
    arguments: dict,
    retriever: Any,
) -> str:
    """
    Execute a tool requested by the Groq model.
    """
    if tool_name != "search_juet_knowledge":
        return json.dumps(
            {"error": f"Unknown tool: {tool_name}"},
            ensure_ascii=False,
        )

    query = arguments.get("query")

    return search_juet_knowledge(
        query=query,
        retriever=retriever,
    )
