import json
import re
from collections import OrderedDict
from threading import Event
from typing import Any, Iterator, TypedDict
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, StateGraph
from agent.juet_tools import JUET_SEARCH_TOOL
from generation.answer_generator import JUETAnswerGenerator
from generation.prompts import create_rag_prompt
# One shared generator owns the retriever, reranker, and LLM clients.
answer_generator = JUETAnswerGenerator(top_k=5)
# Retained for the optional legacy ReAct path.
MAX_AGENT_ITERATIONS = 4
MAX_TOOL_RESULTS = 8
MAX_TOOL_TEXT_CHARS = 2500
HINGLISH_MARKERS = {
    "hai", "hain", "ka", "ki", "ke", "ko", "kya", "kaise",
    "kab", "kahan", "kon", "kaun", "kitna", "kitne", "kitni",
    "mera", "meri", "mere", "iska", "iski", "iske", "batao",
    "btao", "samjhao", "chahiye", "nahi", "nahin", "acha",
    "achha", "aur", "me", "mein", "se", "par", "pe", "wala",
    "wali", "wale", "hota", "hote", "hoti", "bta", "karo",
    "karta", "karte", "karna", "milega", "milta", "placement",
    "admission",
}
def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= char <= "\u097f" for char in text)
def _is_hinglish(text: str) -> bool:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return bool(words & HINGLISH_MARKERS)
def create_prompt(inputs: dict) -> str:
    base_prompt = create_rag_prompt(
        context=inputs["context"],
        question=inputs["question"],
    )
    response_instructions = """
ADDITIONAL RESPONSE STYLE INSTRUCTIONS:
\- You are the friendly JUET College Assistant. Speak naturally, warmly, and confidently.
\- STRICT LANGUAGE MATCHING:
  * If the user writes in English, answer in English.
  * If the user writes in Hindi using Devanagari, answer in natural Hindi using Devanagari.
  * If the user writes in Hinglish/Roman Hindi, answer in Hinglish using English/Roman letters. Do not convert it into formal Hindi or Devanagari.
  * If the user mixes English and Hinglish, keep the same natural mix and script.
\- Give a useful, well-explained answer, normally around 5 to 7 meaningful lines or 4 to 6 sentences. Do not add filler.
\- Start with a direct answer, then explain relevant details clearly.
\- Keep the tone positive, welcoming, and professional without exaggerating JUET's achievements.
\- Never invent statistics, facilities, eligibility criteria, dates, placement outcomes, or other facts.
\- If a specific detail is absent from the context, say so briefly in the user's language, share related available information, and add: "You can also check the official JUET website to confirm this information." Translate that suggestion naturally into the user's language/script.
\- NEVER write citations, source labels, reference numbers, document names, PDF names, page numbers, or a Sources/References section in the answer.
\- Do not describe retrieval, chunks, context, or internal system details.
\- Use readable short paragraphs or bullets only when helpful.
"""
    user_memory = inputs.get("user_memory") or {}
    chat_history = inputs.get("chat_history") or []

    memory_lines = []
    if isinstance(user_memory, dict) and user_memory:
        for key, value in user_memory.items():
            if value:
                memory_lines.append(f"- {key.replace('_', ' ').title()}: {value}")

    history_lines = []
    for message in chat_history[-12:]:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = str(message.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            history_lines.append(
                f"{'User' if role == 'user' else 'Assistant'}: {content[:1500]}"
            )

    memory_context = (
        "\nUSER PROFILE MEMORY (user-provided information; use only when relevant):\n"
        + "\n".join(memory_lines)
        if memory_lines else ""
    )
    history_context = (
        "\nRECENT CONVERSATION HISTORY (use to resolve follow-up questions):\n"
        + "\n".join(history_lines)
        if history_lines else ""
    )
    if memory_context or history_context:
        base_prompt += (
            "\n\nPERSONAL CONTEXT:\n"
            + memory_context
            + history_context
            + "\nIf the user asks about a personal fact explicitly present in profile memory, "
              "answer from that memory. Do not claim it is absent from JUET documents. "
              "Do not infer or invent personal facts."
        )

    question = inputs["question"]
    if _has_devanagari(question):
        language_rule = (
            "The user wrote in Devanagari. Answer in natural Hindi using "
            "Devanagari script."
        )
    elif _is_hinglish(question):
        language_rule = (
            "CRITICAL: The user wrote in Hinglish/Roman Hindi. Answer in "
            "Hinglish using ONLY the English/Latin alphabet. Never use "
            "Hindi/Devanagari characters. Keep common technical and college "
            "terms in English."
        )
    else:
        language_rule = (
            "The user wrote in English. Answer in clear, natural English."
        )
    return (
        f"{base_prompt}\n\n{response_instructions}\n\n"
        "HIGHEST-PRIORITY LANGUAGE OVERRIDE:\n"
        f"{language_rule}\n"
        "Before sending the answer, check that its language and writing "
        "script match the user's question."
    )
def fallback_response(inputs: dict) -> str:
    question = inputs.get("question", "")
    error = inputs.get("error", "I couldn't find this information.")
    if _has_devanagari(question):
        website_note = (
            "Is specific jaankari ke liye aap JUET ki official website "
            "bhi check kar sakte hain."
        )
    elif _is_hinglish(question):
        website_note = (
            "Is detail ko confirm karne ke liye aap JUET ki official "
            "website bhi check kar sakte hain."
        )
    else:
        website_note = (
            "You can also check the official JUET website to confirm "
            "this information."
        )
    return f"{error} {website_note}"
def format_response(inputs: dict) -> dict:
    answer = inputs.get("answer") or ""
    if not answer.strip():
        answer = (
            "I couldn't generate an answer from the available JUET "
            "information. Please try rephrasing your question. Currently "
            "I am learning and will improve over time."
        )
    return {
        "question": inputs["question"],
        "answer": answer.strip(),
        "sources": inputs.get("sources", []),
    }
# ---------------------------------------------------------------------------
# Shared single-pass retrieval
# ---------------------------------------------------------------------------
def retrieve_documents(inputs: dict) -> dict:
    """
    Compatibility wrapper around the shared answer_generator retrieval path.
    Retrieval depth, category/audience filters, deduplication, source grouping,
    and context construction are centralized in answer_generator.py.
    """
    prepared = answer_generator.prepare_retrieval(
        question=inputs["question"],
        semester=inputs.get("semester"),
        audience=inputs.get("audience"),
    )
    return {
        "documents": prepared.get("documents", []),
        "error": prepared.get("error"),
        "prepared": prepared,
    }
def prepare_context(inputs: dict) -> dict:
    retrieval_result = inputs["retrieval"]
    prepared = retrieval_result.get("prepared")
    if prepared is None:
        # Compatibility with callers that supply the old {documents,error}
        # retrieval object directly.
        documents = retrieval_result.get("documents", [])
        if retrieval_result.get("error"):
            return {
                "question": inputs["question"],
                "context": "",
                "sources": [],
                "error": retrieval_result["error"],
            }
        grouped_sources = answer_generator.group_documents_by_source(
            documents,
            max_sources=answer_generator.top_k,
        )
        prepared = {
            "context": answer_generator.build_context(grouped_sources),
            "sources": answer_generator.build_sources(grouped_sources),
            "error": None,
        }
    if prepared.get("error"):
        return {
            "question": inputs["question"],
            "context": "",
            "sources": [],
            "error": prepared["error"],
        }
    return {
        "question": inputs["question"],
        "context": prepared["context"],
        "sources": prepared["sources"],
        "error": None,
    }
# ---------------------------------------------------------------------------
# Legacy ReAct graph retained for compatibility / explicit fallback use.
# The default public APIs below no longer invoke it.
# ---------------------------------------------------------------------------
class JUETAgentState(TypedDict, total=False):
    question: str
    semester: str | None
    audience: str | None
    messages: list[dict]
    documents: list[dict]
    tool_calls: list[dict]
    iterations: int
    prompt: str
    sources: list[dict]
    error: str | None
def react_agent_node(state: JUETAgentState) -> dict:
    response = answer_generator.llm.chat_completion(
        messages=state["messages"],
        tools=[JUET_SEARCH_TOOL],
        tool_choice="auto",
        max_tokens=1200,
    )
    message = response.choices[0].message
    tool_calls = message.tool_calls or []
    assistant_message = message.model_dump(exclude_none=True)
    return {
        "messages": state["messages"] + [assistant_message],
        "tool_calls": tool_calls,
        "iterations": state.get("iterations", 0) + 1,
    }
def _tool_call_value(tool_call: Any, field: str) -> Any:
    if isinstance(tool_call, dict):
        return tool_call.get(field)
    return getattr(tool_call, field, None)
def _function_value(function: Any, field: str) -> Any:
    if isinstance(function, dict):
        return function.get(field)
    return getattr(function, field, None)
def react_tools_node(state: JUETAgentState) -> dict:
    messages = list(state["messages"])
    all_documents = list(state.get("documents", []))
    seen_ids = {
        str(document.get("id"))
        for document in all_documents
        if document.get("id") is not None
    }
    for tool_call in state.get("tool_calls", []):
        tool_call_id = _tool_call_value(tool_call, "id")
        function = _tool_call_value(tool_call, "function")
        tool_name = _function_value(function, "name")
        raw_arguments = _function_value(function, "arguments") or "{}"
        try:
            if tool_name != "search_juet_knowledge":
                observation = {"error": f"Unknown tool: {tool_name}"}
            else:
                arguments = json.loads(raw_arguments)
                query = arguments.get("query", "")
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("Search query cannot be empty.")
                retrieval_result = retrieve_documents(
                    {
                        "question": query.strip(),
                        "semester": state.get("semester"),
                        "audience": state.get("audience"),
                    }
                )
                if retrieval_result["error"]:
                    observation = {
                        "query": query,
                        "error": retrieval_result["error"],
                        "results": [],
                    }
                else:
                    new_documents = retrieval_result["documents"]
                    for document in new_documents:
                        metadata = document.get("metadata") or {}
                        document_id = (
                            document.get("id") or metadata.get("chunk_id")
                        )
                        if document_id is not None:
                            document_id = str(document_id)
                            if document_id in seen_ids:
                                continue
                            seen_ids.add(document_id)
                        all_documents.append(document)
                    observation = {
                        "query": query,
                        "result_count": len(new_documents),
                        "results": [
                            {
                                "text": item.get("text", "")[
                                    :MAX_TOOL_TEXT_CHARS
                                ],
                                "metadata": item.get("metadata", {}),
                            }
                            for item in new_documents[:MAX_TOOL_RESULTS]
                        ],
                    }
        except Exception as error:
            observation = {
                "error": f"Tool execution failed: {error}",
                "results": [],
            }
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": json.dumps(
                    observation,
                    ensure_ascii=False,
                    default=str,
                ),
            }
        )
    return {"messages": messages, "documents": all_documents}
def route_after_agent(state: JUETAgentState) -> str:
    if (
        state.get("tool_calls")
        and state.get("iterations", 0) < MAX_AGENT_ITERATIONS
    ):
        return "tools"
    return "prepare_final"
def prepare_final_node(state: JUETAgentState) -> dict:
    documents = state.get("documents", [])
    if not documents:
        return {
            "prompt": "",
            "sources": [],
            "error": (
                "I couldn't find relevant information in the available "
                "JUET documents for this question."
            ),
        }
    prepared = prepare_context(
        {
            "question": state["question"],
            "retrieval": {"documents": documents, "error": None},
        }
    )
    if prepared["error"]:
        return {
            "prompt": "",
            "sources": [],
            "error": prepared["error"],
        }
    return {
        # OLD (BUG): referenced undefined names `user_memory` / `chat_history`,
        # which raised NameError whenever the legacy ReAct path reached here.
        # "prompt": create_prompt({
        #     **prepared,
        #     "user_memory": user_memory or {},
        #     "chat_history": chat_history or [],
        # }),
        # NEW: read them from the agent state (safe defaults when absent).
        "prompt": create_prompt({
            **prepared,
            "user_memory": state.get("user_memory") or {},
            "chat_history": state.get("chat_history") or [],
        }),
        "sources": prepared["sources"],
        "error": None,
    }
react_builder = StateGraph(JUETAgentState)
react_builder.add_node("agent", react_agent_node)
react_builder.add_node("tools", react_tools_node)
react_builder.add_node("prepare_final", prepare_final_node)
react_builder.set_entry_point("agent")
react_builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {"tools": "tools", "prepare_final": "prepare_final"},
)
react_builder.add_edge("tools", "agent")
react_builder.add_edge("prepare_final", END)
react_graph = react_builder.compile()
def _initial_agent_state(
    question: str,
    semester=None,
    audience=None,
) -> dict:
    system_message = {
        "role": "system",
        "content": (
            "You are the JUET College Assistant operating as a ReAct agent. "
            "For questions about JUET, you MUST use the "
            "search_juet_knowledge tool before answering. You may search "
            "more than once if more evidence is required. Use retrieved "
            "documents as evidence. Never invent JUET facts, dates, names, "
            "fees, statistics, or policies. Do not reveal internal reasoning. "
            "After gathering sufficient evidence, stop calling tools."
        ),
    }
    return {
        "question": question,
        "semester": semester,
        "audience": audience,
        "messages": [
            system_message,
            {"role": "user", "content": question},
        ],
        "documents": [],
        "tool_calls": [],
        "iterations": 0,
    }
def _is_name_question(question: str) -> bool:
    text = (question or "").lower().strip()
    patterns = (
        r"\bwhat is my name\b",
        r"\bwhat's my name\b",
        r"\bdo you know my name\b",
        r"\bmera naam kya hai\b",
        r"\bmera name kya hai\b",
        r"\bmain ka naam kya hai\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


# ---------------------------------------------------------------------------
# NEW (Long-term memory): answer personal questions for every remembered fact,
# not just the name. Old name-only behaviour is preserved as the first check.
# ---------------------------------------------------------------------------
_PERSONAL_QUESTION_PATTERNS = {
    "branch": (
        r"\bwhat(?:'s| is)? my branch\b",
        r"\bwhich branch am i\b",
        r"\bmeri branch kya hai\b",
    ),
    "year": (
        r"\bwhich year am i in\b",
        r"\bwhat year am i in\b",
        r"\bmain kis year me(?:in)? h(?:u|oo)n?\b",
    ),
    "hometown": (
        r"\bwhere am i from\b",
        r"\bmain kah(?:a|aa)n se h(?:u|oo)n?\b",
    ),
    "hostel": (
        r"\bwhich hostel do i (?:live|stay) in\b",
        r"\bmera hostel kaun(?:sa)? hai\b",
    ),
    "interests": (
        r"\bwhat are my interests\b",
        r"\bmere interests kya hain\b",
    ),
}


def _personal_memory_answer(question: str, user_memory: dict | None):
    # OLD (name-only version, replaced):
    # if not _is_name_question(question):
    #     return None
    # name = (user_memory or {}).get("name")
    # if not name:
    #     return None
    # if _has_devanagari(question) or _is_hinglish(question):
    #     return f"Aapka naam {name} hai."
    # return f"Your name is {name}."
    memory = user_memory or {}
    hinglish = _has_devanagari(question) or _is_hinglish(question)
    if _is_name_question(question):
        name = memory.get("name")
        if not name:
            return None
        return f"Aapka naam {name} hai." if hinglish else f"Your name is {name}."
    text = (question or "").lower().strip()
    for key, patterns in _PERSONAL_QUESTION_PATTERNS.items():
        if not any(re.search(pattern, text) for pattern in patterns):
            continue
        value = memory.get(key)
        if not value:
            return None
        label = key.replace("_", " ")
        if hinglish:
            return f"Aapka {label} {value} hai."
        return f"Your {label} is {value}."
    return None


# ---------------------------------------------------------------------------
# NEW (Retrieval quality): context-aware follow-up question rewriting.
# Short follow-ups ("what about its fees?", "uska date kya hai?") retrieve
# poorly on their own. For RETRIEVAL ONLY, fold in the previous user
# question so hybrid search gets the real topic; the LLM still receives the
# user's original wording.
# ---------------------------------------------------------------------------
_FOLLOWUP_PRONOUNS = {
    "it", "its", "that", "this", "those", "they", "them", "there",
    "uska", "uski", "iska", "iski", "usme", "isme", "waha", "wahan",
    "woh", "wo", "ye", "yeh", "unka", "inka",
}


def _resolve_followup_question(question: str, chat_history) -> str:
    words = re.findall(r"[a-zA-Z\u0900-\u097f]+", (question or "").lower())
    if len(words) > 8:
        return question
    is_short = len(words) <= 4
    has_pronoun = bool(set(words) & _FOLLOWUP_PRONOUNS)
    if not (is_short or has_pronoun):
        return question
    for message in reversed(chat_history or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        previous = str(message.get("content") or "").strip()
        if previous and previous.lower() != question.lower():
            return f"{previous[:300]} (follow-up: {question})"
    return question


def _prepare_single_pass(
    question: str,
    semester=None,
    audience=None,
    user_memory=None,
    chat_history=None,
) -> dict:
    # OLD: retrieval used the raw question only.
    # retrieval = retrieve_documents(
    #     {"question": question, "semester": semester, "audience": audience}
    # )
    # NEW: resolve short follow-ups against recent chat history so that
    # "what about its fees?" retrieves documents about the previous topic.
    retrieval_question = _resolve_followup_question(question, chat_history)
    retrieval = retrieve_documents(
        {
            "question": retrieval_question,
            "semester": semester,
            "audience": audience,
        }
    )
    prepared = prepare_context(
        {"question": question, "retrieval": retrieval}
    )
    if prepared.get("error"):
        return {
            "question": question,
            "prompt": "",
            "sources": [],
            "error": prepared["error"],
        }
    return {
        "question": question,
        "prompt": create_prompt({
            **prepared,
            "user_memory": user_memory or {},
            "chat_history": chat_history or [],
        }),
        "sources": prepared["sources"],
        "error": None,
    }
# ---------------------------------------------------------------------------
# Public non-streaming API: one retrieval pass + one final LLM call.
# ---------------------------------------------------------------------------
def ask_juet(question, semester=None, audience=None, user_memory=None, chat_history=None):
    if not isinstance(question, str) or not question.strip():
        return {
            "question": question,
            "answer": "Please enter a question about JUET.",
            "sources": [],
        }
    question = question.strip()
    memory_answer = _personal_memory_answer(question, user_memory)
    if memory_answer:
        return format_response({
            "question": question,
            "answer": memory_answer,
            "sources": [],
        })
    try:
        prepared = _prepare_single_pass(
            question, semester, audience, user_memory, chat_history
        )
        if prepared["error"]:
            return format_response(
                {
                    "question": question,
                    "answer": fallback_response(
                        {"question": question, "error": prepared["error"]}
                    ),
                    "sources": [],
                }
            )
        answer = answer_generator.llm.generate(
            prompt=prepared["prompt"],
            max_tokens=1200,
        )
        return format_response(
            {
                "question": question,
                "answer": answer,
                "sources": prepared["sources"],
            }
        )
    except Exception as error:
        return {
            "question": question,
            "answer": (
                "I couldn't generate an answer right now. Please try again. "
                f"Error: {error}"
            ),
            "sources": [],
        }
def ask_juet_react(question, semester=None, audience=None):
    """Explicit legacy ReAct mode; incurs additional agent and retrieval calls."""
    if not isinstance(question, str) or not question.strip():
        return {
            "question": question,
            "answer": "Please enter a question about JUET.",
            "sources": [],
        }
    question = question.strip()
    state = react_graph.invoke(
        _initial_agent_state(question, semester, audience),
        config={"recursion_limit": 20},
    )
    if state.get("error"):
        return format_response(
            {
                "question": question,
                "answer": fallback_response(
                    {"question": question, "error": state["error"]}
                ),
                "sources": [],
            }
        )
    answer = answer_generator.llm.generate(
        prompt=state["prompt"],
        max_tokens=1200,
    )
    return format_response(
        {
            "question": question,
            "answer": answer,
            "sources": state.get("sources", []),
        }
    )
juet_chain = RunnableLambda(
    lambda inputs: ask_juet(
        question=inputs.get("question"),
        semester=inputs.get("semester"),
        audience=inputs.get("audience"),
        user_memory=inputs.get("user_memory"),
        chat_history=inputs.get("chat_history"),
    )
)
# ---------------------------------------------------------------------------
# Public streaming API. SSE event names and payload shapes are unchanged.
# ---------------------------------------------------------------------------
def stream_juet(
    question: str,
    semester=None,
    audience=None,
    cancellation_event: Event | None = None,
    user_memory=None,
    chat_history=None,
) -> Iterator[dict]:
    if not isinstance(question, str) or not question.strip():
        yield {
            "event": "error",
            "message": "Please enter a question about JUET.",
        }
        return
    question = question.strip()
    if cancellation_event is not None and cancellation_event.is_set():
        return
    memory_answer = _personal_memory_answer(question, user_memory)
    if memory_answer:
        yield {"event": "token", "token": memory_answer}
        yield {"event": "sources", "sources": []}
        yield {"event": "done"}
        return
    try:
        # Deterministic single retrieval pass; no ReAct decision LLM calls.
        prepared = _prepare_single_pass(
            question, semester, audience, user_memory, chat_history
        )
        if cancellation_event is not None and cancellation_event.is_set():
            return
        if prepared["error"]:
            yield {
                "event": "token",
                "token": fallback_response(
                    {"question": question, "error": prepared["error"]}
                ),
            }
            yield {"event": "sources", "sources": []}
            yield {"event": "done"}
            return
        generated_anything = False
        token_iterator = iter(
            answer_generator.llm.stream(
                prompt=prepared["prompt"],
                max_tokens=1200,
            )
        )
        try:
            for token in token_iterator:
                if cancellation_event is not None and cancellation_event.is_set():
                    return
                if token:
                    generated_anything = True
                    yield {"event": "token", "token": token}
        finally:
            close = getattr(token_iterator, "close", None)
            if callable(close):
                close()
        if cancellation_event is not None and cancellation_event.is_set():
            return
        if not generated_anything:
            yield {
                "event": "token",
                "token": (
                    "I couldn't generate an answer from the available "
                    "JUET information. Please try rephrasing your question."
                ),
            }
        yield {"event": "sources", "sources": prepared["sources"]}
        yield {"event": "done"}
    except Exception as error:
        yield {
            "event": "error",
            "message": f"Failed to generate answer: {error}",
        }
def stream_juet_react(
    question: str,
    semester=None,
    audience=None,
    cancellation_event: Event | None = None,
) -> Iterator[dict]:
    """Explicit legacy ReAct streaming mode, retained for compatibility."""
    if not isinstance(question, str) or not question.strip():
        yield {
            "event": "error",
            "message": "Please enter a question about JUET.",
        }
        return
    question = question.strip()
    if cancellation_event is not None and cancellation_event.is_set():
        return
    try:
        state = react_graph.invoke(
            _initial_agent_state(question, semester, audience),
            config={"recursion_limit": 20},
        )
        if cancellation_event is not None and cancellation_event.is_set():
            return
        if state.get("error"):
            yield {
                "event": "token",
                "token": fallback_response(
                    {"question": question, "error": state["error"]}
                ),
            }
            yield {"event": "sources", "sources": []}
            yield {"event": "done"}
            return
        generated_anything = False
        token_iterator = iter(
            answer_generator.llm.stream(
                prompt=state["prompt"],
                max_tokens=1200,
            )
        )
        try:
            for token in token_iterator:
                if cancellation_event is not None and cancellation_event.is_set():
                    return
                generated_anything = True
                yield {"event": "token", "token": token}
        finally:
            close = getattr(token_iterator, "close", None)
            if callable(close):
                close()
        if cancellation_event is not None and cancellation_event.is_set():
            return
        if not generated_anything:
            yield {
                "event": "token",
                "token": (
                    "I couldn't generate an answer from the available "
                    "JUET information. Please try rephrasing your question."
                ),
            }
        yield {"event": "sources", "sources": state.get("sources", [])}
        yield {"event": "done"}
    except Exception as error:
        yield {
            "event": "error",
            "message": f"Failed to generate answer: {error}",
        }
