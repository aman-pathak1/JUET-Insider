import json
# import json  # OLD: duplicate import (cleanup — kept as comment)
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, List, Optional
from uuid import UUID, uuid4
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
# Load environment variables before importing the workflow (LLM clients may
# read their configuration during module import).
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
import os
from dotenv import load_dotenv
load_dotenv()
print("Tracing:", os.getenv("LANGSMITH_TRACING"))
print("Project:", os.getenv("LANGSMITH_PROJECT"))
print("API Key Loaded:", bool(os.getenv("LANGSMITH_API_KEY")))
from graph.workflow import juet_chain, stream_juet   # noqa: E402
from api.chat_storage import (   # noqa: E402
    add_message,
    create_conversation,
    delete_conversation,
    ensure_user,
    get_conversation,
    get_messages,
    get_user_memory,
    remember_explicit_name,
    # NEW: long-term memory + UI enhancement helpers
    remember_explicit_facts,
    delete_user_memory,
    rename_conversation,
    init_db,
    list_conversations,
)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app = FastAPI(
    title="JUET College Information Chatbot API",
    description=(
        "JUET RAG chatbot API with persistent SQLite chat history "
        "and background generation."
    ),
    # version="1.6.0",  # OLD
    version="2.0.0",  # NEW: cancel endpoint, multi-fact memory, rename, retrieval upgrades
)

# ---------------------------------------------------------------------------
# CORS: Allow localhost (dev) + Cloud Run frontend URL (production)
# Set FRONTEND_URL env var in Cloud Run to your frontend service URL.
# ---------------------------------------------------------------------------
_ALLOWED_ORIGINS = [
    "http://localhost:8501",      # Streamlit (old)
    "http://127.0.0.1:8501",
    "http://localhost:3000",      # React frontend
    "http://127.0.0.1:3000",
    "http://localhost:5173",      # Vite default, in case it is used
    "http://127.0.0.1:5173",
]
_frontend_url = os.getenv("FRONTEND_URL", "").strip()
if _frontend_url:
    _ALLOWED_ORIGINS.append(_frontend_url)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ---------------------------------------------------------------------------
# Academic calendar downloads
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if not (PROJECT_ROOT / "data" / "raw").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
ACADEMIC_CALENDARS = {
    "odd": {
        "path": PROJECT_ROOT / "data" / "raw" / "ACOddSem2026-27(1).pdf",
        "filename": "JUET_Odd_Semester_Calendar_2026-27.pdf",
    },
    "even": {
        "path": PROJECT_ROOT / "data" / "raw" / "JUET-AcadCalenderEvenSem2027(1).pdf",
        "filename": "JUET_Even_Semester_Calendar_2027.pdf",
    },
}
@app.get("/documents/academic-calendar/{semester}")
def download_academic_calendar(semester: str):
    semester = semester.strip().lower()
    calendar = ACADEMIC_CALENDARS.get(semester)
    if calendar is None:
        raise HTTPException(
            status_code=404,
            detail="Calendar not found. Choose odd or even semester.",
        )
    pdf_path = calendar["path"]
    if not pdf_path.is_file():
        logger.error("Academic calendar not found: %s", pdf_path)
        raise HTTPException(
            status_code=404,
            detail=f"Academic calendar PDF not found: {pdf_path.name}",
        )
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=calendar["filename"],
    )
# ---------------------------------------------------------------------------
# Background job management
# ---------------------------------------------------------------------------
_executor = ThreadPoolExecutor(
    max_workers=4,
    thread_name_prefix="juet-generation",
)
_jobs_lock = threading.RLock()
_jobs = {}
_thread_active_job = {}
# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    user_id: str
    thread_id: str
    request_id: Optional[str] = None
    semester: Optional[str] = None
    audience: Optional[str] = None
class CreateConversationRequest(BaseModel):
    user_id: str
    title: str = "New chat"
class UserRequest(BaseModel):
    user_id: str
# NEW request models (rename + cancel support)
class RenameConversationRequest(BaseModel):
    user_id: str
    title: str = Field(..., min_length=1, max_length=80)
class CancelRequest(BaseModel):
    user_id: str
    thread_id: str
class SourceResponse(BaseModel):
    source_id: int
    document: str
    section: str
    page: Any
    academic_year: Any
    audience: Any
    semester: Any
    doc_type: Any
class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceResponse]
# ---------------------------------------------------------------------------
# Validation and normalization
# ---------------------------------------------------------------------------
def validate_uuid(value: str, field_name: str) -> str:
    try:
        return str(UUID(value))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_name}.",
        )
def normalize_values(question, semester, audience):
    question = (question or "").strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )
    semester = semester.strip().lower() if semester else None
    audience = audience.strip().lower() if audience else None
    if semester not in (None, "", "none", "odd", "even"):
        raise HTTPException(
            status_code=400,
            detail="Semester must be odd, even or none.",
        )
    if audience not in (
        None,
        "",
        "none",
        "student",
        "students",
        "faculty",
        "staff",
        "teacher",
        "teachers",
    ):
        raise HTTPException(
            status_code=400,
            detail="Audience must be students, faculty or none.",
        )
    return (
        question,
        None if semester in ("", "none") else semester,
        None if audience in ("", "none") else audience,
    )
# ---------------------------------------------------------------------------
# Job state helpers
# ---------------------------------------------------------------------------
def job_status(user_id: str, thread_id: str):
    key = (user_id, thread_id)
    with _jobs_lock:
        request_id = _thread_active_job.get(key)
        if request_id:
            job = _jobs.get(request_id)
            if job:
                return {
                    "thread_id": thread_id,
                    "request_id": request_id,
                    "status": job.get("status", "generating"),
                    "is_generating": job.get("status") == "generating",
                    "error": job.get("error"),
                }
            # Defensive cleanup if an active-job pointer became stale.
            _thread_active_job.pop(key, None)
        # Preserve the previous behavior of reporting the latest completed
        # job for this conversation when no job is active.
        for job in reversed(tuple(_jobs.values())):
            if job["user_id"] == user_id and job["thread_id"] == thread_id:
                return {
                    "thread_id": thread_id,
                    "status": job["status"],
                    "is_generating": False,
                    "error": job.get("error"),
                }
    return {
        "thread_id": thread_id,
        "status": "idle",
        "is_generating": False,
        "error": None,
    }
def _set_job_error(request_id: str, message: str):
    with _jobs_lock:
        job = _jobs.get(request_id)
        if job is not None:
            job["error"] = message
def _finish_job(key, request_id: str, status: str):
    with _jobs_lock:
        job = _jobs.get(request_id)
        if job is not None:
            job["status"] = status
        if _thread_active_job.get(key) == request_id:
            _thread_active_job.pop(key, None)
# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------
@app.on_event("startup")
def startup():
    init_db()
@app.on_event("shutdown")
def shutdown():
    _executor.shutdown(wait=False, cancel_futures=False)
# ---------------------------------------------------------------------------
# Basic endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "message": "JUET Chatbot API",
        "status": "running",
        "docs": "/docs",
    }
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "JUET Chatbot API",
    }
# ---------------------------------------------------------------------------
# User and conversation endpoints
# ---------------------------------------------------------------------------
@app.post("/users/anonymous")
def register_anonymous_user(request: UserRequest):
    user_id = validate_uuid(request.user_id, "user_id")
    ensure_user(user_id)
    return {"user_id": user_id}
@app.post("/conversations")
def new_conversation(request: CreateConversationRequest):
    user_id = validate_uuid(request.user_id, "user_id")
    return create_conversation(user_id, request.title.strip() or "New chat")
@app.get("/users/{user_id}/conversations")
def conversations_for_user(user_id: str):
    user_id = validate_uuid(user_id, "user_id")
    conversations = list_conversations(user_id)
    # One lock acquisition for the in-memory job snapshot, rather than
    # repeatedly acquiring it for every conversation.
    with _jobs_lock:
        active_jobs = {
            thread_id: _jobs.get(request_id, {})
            for (job_user_id, thread_id), request_id in _thread_active_job.items()
            if job_user_id == user_id
        }
    for conversation in conversations:
        thread_id = conversation["thread_id"]
        active_job = active_jobs.get(thread_id)
        conversation["is_generating"] = bool(
            active_job and active_job.get("status") == "generating"
        )
        conversation["generation_status"] = (
            active_job.get("status") if active_job else "idle"
        )
    return {"conversations": conversations}
@app.get("/users/{user_id}/conversations/{thread_id}")
def conversation_messages(user_id: str, thread_id: str):
    user_id = validate_uuid(user_id, "user_id")
    thread_id = validate_uuid(thread_id, "thread_id")
    messages = get_messages(user_id, thread_id)
    if messages is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )
    return {
        "thread_id": thread_id,
        "messages": messages,
    }
@app.get("/users/{user_id}/conversations/{thread_id}/status")
def conversation_status(user_id: str, thread_id: str):
    user_id = validate_uuid(user_id, "user_id")
    thread_id = validate_uuid(thread_id, "thread_id")
    if not get_conversation(user_id, thread_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )
    return job_status(user_id, thread_id)
@app.get("/users/{user_id}/conversations/{thread_id}/state")
def conversation_state(user_id: str, thread_id: str):
    """
    Combined polling endpoint: returns messages and generation status in one
    request. Existing messages and status endpoints remain available for
    backward compatibility. The Streamlit frontend can switch to this route
    in the app.py optimization step to halve its active-chat polling calls.
    """
    user_id = validate_uuid(user_id, "user_id")
    thread_id = validate_uuid(thread_id, "thread_id")
    conversation = get_conversation(user_id, thread_id)
    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )
    messages = get_messages(user_id, thread_id)
    return {
        "thread_id": thread_id,
        "messages": messages or [],
        **job_status(user_id, thread_id),
    }
@app.delete("/users/{user_id}/conversations/{thread_id}")
def remove_conversation(user_id: str, thread_id: str):
    user_id = validate_uuid(user_id, "user_id")
    thread_id = validate_uuid(thread_id, "thread_id")
    key = (user_id, thread_id)
    with _jobs_lock:
        request_id = _thread_active_job.pop(key, None)
        if request_id and request_id in _jobs:
            _jobs[request_id]["status"] = "cancelled"
            _jobs[request_id]["cancel_event"].set()
    deleted = delete_conversation(user_id, thread_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )
    return {
        "deleted": True,
        "thread_id": thread_id,
    }
# ---------------------------------------------------------------------------
# NEW: conversation rename, generation cancel, and user-memory endpoints
# ---------------------------------------------------------------------------
@app.patch("/users/{user_id}/conversations/{thread_id}")
def rename_conversation_endpoint(
    user_id: str,
    thread_id: str,
    request: RenameConversationRequest,
):
    """NEW (UI enhancement): rename a conversation from the frontend."""
    user_id = validate_uuid(user_id, "user_id")
    thread_id = validate_uuid(thread_id, "thread_id")
    if not rename_conversation(user_id, thread_id, request.title):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"thread_id": thread_id, "title": request.title.strip()[:80]}


@app.post("/chat/cancel")
def cancel_generation(request: CancelRequest):
    """NEW (Streaming UX): stop an in-flight generation for a conversation."""
    user_id = validate_uuid(request.user_id, "user_id")
    thread_id = validate_uuid(request.thread_id, "thread_id")
    key = (user_id, thread_id)
    with _jobs_lock:
        request_id = _thread_active_job.get(key)
        job = _jobs.get(request_id) if request_id else None
        if job is not None:
            job["cancel_event"].set()
            job["status"] = "cancelled"
            return {"cancelled": True, "request_id": request_id}
    return {"cancelled": False, "status": "idle"}


@app.get("/users/{user_id}/memory")
def read_user_memory(user_id: str):
    """NEW (Long-term memory): expose what the assistant remembers."""
    user_id = validate_uuid(user_id, "user_id")
    return {"user_id": user_id, "memory": get_user_memory(user_id)}


@app.delete("/users/{user_id}/memory")
def clear_user_memory(user_id: str, key: Optional[str] = None):
    """NEW (Long-term memory): forget one fact (?key=...) or everything."""
    user_id = validate_uuid(user_id, "user_id")
    removed = delete_user_memory(user_id, key)
    return {"user_id": user_id, "removed": removed}
# ---------------------------------------------------------------------------
# Background chat generation
# ---------------------------------------------------------------------------
@app.post("/chat/start")
def start_chat_generation(request: ChatRequest):
    question, semester, audience = normalize_values(
        request.question,
        request.semester,
        request.audience,
    )
    user_id = validate_uuid(request.user_id, "user_id")
    thread_id = validate_uuid(request.thread_id, "thread_id")
    request_id = (
        validate_uuid(request.request_id, "request_id")
        if request.request_id
        else None
    )
    if not request_id:
        raise HTTPException(
            status_code=400,
            detail="request_id is required.",
        )
    if not get_conversation(user_id, thread_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )
    key = (user_id, thread_id)
    cancel_event = threading.Event()
    with _jobs_lock:
        if request_id in _jobs:
            raise HTTPException(
                status_code=409,
                detail="Duplicate request_id.",
            )
        if key in _thread_active_job:
            raise HTTPException(
                status_code=409,
                detail="This conversation already has an active generation.",
            )
        _jobs[request_id] = {
            "user_id": user_id,
            "thread_id": thread_id,
            "status": "generating",
            "error": None,
            "cancel_event": cancel_event,
        }
        _thread_active_job[key] = request_id
    try:
        add_message(user_id, thread_id, "user", question)
        # remember_explicit_name(user_id, question)  # OLD: name-only memory
        remember_explicit_facts(user_id, question)  # NEW: multi-fact long-term memory
    except Exception as exc:
        _finish_job(key, request_id, "failed")
        logger.exception("Could not persist user message")
        raise HTTPException(
            status_code=500,
            detail="Could not save your message.",
        ) from exc
    def worker():
        answer_parts = []
        final_status = "failed"
        try:
            for item in stream_juet(
                question=question,
                semester=semester,
                audience=audience,
                cancellation_event=cancel_event,
                user_memory=get_user_memory(user_id),
                chat_history=get_messages(user_id, thread_id) or [],
            ):
                if cancel_event.is_set():
                    break
                event_name = item.get("event", "message")
                if event_name == "token":
                    token = item.get("token", "")
                    if token:
                        answer_parts.append(str(token))
                elif event_name == "error":
                    raise RuntimeError(
                        item.get("message", "Generation failed.")
                    )
                elif event_name == "done":
                    break
            answer = "".join(answer_parts).strip()
            if cancel_event.is_set():
                final_status = "cancelled"
            elif answer:
                add_message(user_id, thread_id, "assistant", answer)
                final_status = "completed"
            else:
                _set_job_error(
                    request_id,
                    "No answer was generated. Please try again.",
                )
                final_status = "failed"
        except Exception as exc:
            logger.exception(
                "Background generation failed for thread %s",
                thread_id,
            )
            _set_job_error(request_id, str(exc))
            final_status = "failed"
        finally:
            _finish_job(key, request_id, final_status)
    try:
        _executor.submit(worker)
    except RuntimeError as exc:
        _set_job_error(request_id, "Could not start generation worker.")
        _finish_job(key, request_id, "failed")
        logger.exception("Could not submit generation worker")
        raise HTTPException(
            status_code=503,
            detail="Generation service is busy. Please retry.",
        ) from exc
    return {
        "request_id": request_id,
        "thread_id": thread_id,
        "status": "generating",
    }
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Token-streaming chat endpoint (Server-Sent Events)
# ---------------------------------------------------------------------------
def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
@app.post("/chat/stream")
def stream_chat(request: ChatRequest):
    """Stream LLM tokens immediately and persist the completed answer."""
    question, semester, audience = normalize_values(
        request.question, request.semester, request.audience
    )
    user_id = validate_uuid(request.user_id, "user_id")
    thread_id = validate_uuid(request.thread_id, "thread_id")
    request_id = (
        validate_uuid(request.request_id, "request_id")
        if request.request_id else str(uuid4())
    )
    if not get_conversation(user_id, thread_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    key = (user_id, thread_id)
    cancel_event = threading.Event()
    with _jobs_lock:
        if request_id in _jobs:
            raise HTTPException(status_code=409, detail="Duplicate request_id.")
        if key in _thread_active_job:
            raise HTTPException(
                status_code=409,
                detail="This conversation already has an active generation.",
            )
        _jobs[request_id] = {
            "user_id": user_id,
            "thread_id": thread_id,
            "status": "generating",
            "error": None,
            "cancel_event": cancel_event,
        }
        _thread_active_job[key] = request_id
    try:
        add_message(user_id, thread_id, "user", question)
        # remember_explicit_name(user_id, question)  # OLD: name-only memory
        remember_explicit_facts(user_id, question)  # NEW: multi-fact long-term memory
    except Exception as exc:
        _finish_job(key, request_id, "failed")
        logger.exception("Could not persist user message before streaming")
        raise HTTPException(
            status_code=500, detail="Could not save your message."
        ) from exc
    def event_stream():
        answer_parts = []
        final_status = "failed"
        try:
            yield _sse_event({
                "event": "start",
                "request_id": request_id,
                "thread_id": thread_id,
            })
            for item in stream_juet(
                question=question,
                semester=semester,
                audience=audience,
                cancellation_event=cancel_event,
                user_memory=get_user_memory(user_id),
                chat_history=get_messages(user_id, thread_id) or [],
            ):
                if cancel_event.is_set():
                    final_status = "cancelled"
                    break
                event_name = item.get("event", "message")
                if event_name == "token":
                    token = item.get("token", "")
                    if token:
                        token = str(token)
                        answer_parts.append(token)
                        yield _sse_event({"event": "token", "token": token})
                elif event_name == "sources":
                    yield _sse_event({
                        "event": "sources",
                        "sources": item.get("sources", []),
                    })
                elif event_name == "error":
                    raise RuntimeError(
                        item.get("message", "Answer generation failed.")
                    )
                elif event_name == "done":
                    break
            if cancel_event.is_set():
                final_status = "cancelled"
                yield _sse_event({"event": "cancelled"})
                return
            answer = "".join(answer_parts).strip()
            if not answer:
                message = "No answer was generated. Please try again."
                _set_job_error(request_id, message)
                final_status = "failed"
                yield _sse_event({"event": "error", "message": message})
                return
            add_message(user_id, thread_id, "assistant", answer)
            final_status = "completed"
            yield _sse_event({"event": "done"})
        except GeneratorExit:
            cancel_event.set()
            final_status = "cancelled"
            raise
        except Exception as exc:
            logger.exception("Streaming generation failed for thread %s", thread_id)
            _set_job_error(request_id, str(exc))
            final_status = "failed"
            yield _sse_event({"event": "error", "message": str(exc)})
        finally:
            _finish_job(key, request_id, final_status)
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
# Non-streaming chat compatibility endpoint
# ---------------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    question, semester, audience = normalize_values(
        request.question,
        request.semester,
        request.audience,
    )
    user_id = validate_uuid(request.user_id, "user_id")
    thread_id = validate_uuid(request.thread_id, "thread_id")
    if not get_conversation(user_id, thread_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )
    try:
        add_message(user_id, thread_id, "user", question)
        # remember_explicit_name(user_id, question)  # OLD: name-only memory
        remember_explicit_facts(user_id, question)  # NEW: multi-fact long-term memory
        result = juet_chain.invoke(
            {
                "question": question,
                "semester": semester,
                "audience": audience,
                "user_memory": get_user_memory(user_id),
                "chat_history": get_messages(user_id, thread_id) or [],
            }
        )
        answer = str(result["answer"])
        add_message(user_id, thread_id, "assistant", answer)
        return {
            "question": result["question"],
            "answer": answer,
            "sources": result["sources"],
        }
    except Exception as exc:
        logger.exception("Non-streaming JUET chat request failed")
        raise HTTPException(
            status_code=500,
            detail="Failed to generate an answer.",
        ) from exc