import json

import logging

import os

import re

import uuid

import requests
import queue
import threading
import time

import streamlit as st

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unanswered_store import (

    save_pending,

    find_record,

    resolve_record,

)

st.set_page_config(

    page_title="JUET Assistant",

    page_icon=None,

    layout="wide",

    initial_sidebar_state="expanded",

)

# On Cloud Run, set BACKEND_API_URL env var to the backend service URL.
# Falls back to localhost for local development.
DEFAULT_API_URL = os.environ.get("BACKEND_API_URL", "http://127.0.0.1:8000")

REQUEST_TIMEOUT = 180

WELCOME_MESSAGE = (

    "Welcome to the JUET Assistant! I'm here to help you explore "

    "admissions, academic programs, placements, campus facilities, "

    "examinations, and student services. How can I assist you today?"

)
# ---------------------------------------------------------# Chat styling - retained from the existing frontend# ---------------------------------------------------------
st.markdown(

    """

    <style>

        :root {

            --juet-border: rgba(128, 128, 128, 0.25);

        }

        .block-container {

            max-width: 980px;

            padding-top: 1.5rem;

            padding-bottom: 7rem;

        }

        [data-testid="stSidebar"] {

            border-right: 1px solid var(--juet-border);

        }

        .juet-brand {

            font-size: 1.15rem;

            font-weight: 700;

            letter-spacing: -0.02em;

            margin-bottom: 0.15rem;

        }

        .juet-subtitle {

            color: var(--text-color);

            opacity: 0.65;

            font-size: 0.82rem;

            margin-bottom: 1.2rem;

        }

        .juet-welcome {

            border: 1px solid var(--juet-border);

            border-radius: 18px;

            padding: 1.5rem;

            margin: 1.5rem auto;

            max-width: 760px;

            background: var(--secondary-background-color);

        }

        .juet-welcome h2 {

            margin-top: 0;

            font-size: 1.55rem;

        }

        .juet-muted {

            opacity: 0.68;

            font-size: 0.88rem;

        }

        div[data-testid="stChatMessage"] {

            border: 1px solid transparent;

            border-radius: 14px;

            padding: 0.65rem 0.85rem;

        }

        /* Hide Streamlit's default chat avatars. */

        [data-testid="stChatMessageAvatar"],

        [data-testid="stChatMessage"] [data-testid="stAvatar"] {

            display: none !important;

            width: 0 !important;

            min-width: 0 !important;

            margin: 0 !important;

        }

        [data-testid="stChatMessage"] {

            gap: 0 !important;

        }

        div[data-testid="stChatInput"] {

            max-width: 900px;

            margin-left: auto;

            margin-right: auto;

        }

        [data-testid="stSpinner"] svg {

            color: #22c55e !important;

            fill: #22c55e !important;

        }

        [data-testid="stSpinner"] p {

            color: #22c55e !important;

            font-weight: 600;

        }

        .stButton button {

            border-radius: 10px;

        }

        /* The active conversation uses Streamlit's primary button style. */

        .juet-active-chat {

            border: 1px solid rgba(34, 197, 94, 0.55);

            border-radius: 12px;

        }

        [data-testid="stExpander"] {

            border: 1px solid var(--juet-border);

            border-radius: 12px;

        }

        footer {

            visibility: hidden;

        }

    </style>

    """,

    unsafe_allow_html=True,

)
# ---------------------------------------------------------# Session state# ---------------------------------------------------------
def init_state():

    defaults = {

        "messages": [{"role": "assistant", "content": WELCOME_MESSAGE}],

        "conversations": [],

        "api_url": DEFAULT_API_URL,

        "semester": "None",

        "audience": "None",

        "last_error": None,

        "user_id": None,

        "thread_id": None,

        "active_request_id": None,

        "pending_question": None,

        "_stream_answer": "",

        "_last_polled_thread_id": None,

        "_last_polled_status": None,

    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value

init_state()
# ---------------------------------------------------------# API helpers and persistent conversation history# ---------------------------------------------------------
def api_request(method, endpoint, **kwargs):

    url = st.session_state.api_url.rstrip("/") + endpoint

    response = requests.request(

        method,

        url,

        timeout=REQUEST_TIMEOUT,

        **kwargs,

    )

    if response.status_code >= 400:

        try:

            detail = response.json().get("detail", response.text)

        except Exception:

            detail = response.text

        raise RuntimeError(f"API returned {response.status_code}: {detail}")

    if response.status_code == 204 or not response.content:

        return {}

    return response.json()

def render_calendar_download(question):

    text = (question or "").lower()

    download_terms = [

        "download",

        "pdf",

        "download karna",

        "download chahiye",

        "pdf chahiye",

    ]

    calendar_terms = [

        "calendar",

        "schedule",

        "semester",

        "academic",

        "exam",

    ]

    if not any(term in text for term in download_terms):

        return

    if not any(term in text for term in calendar_terms):

        return

    if "odd" in text:

        semesters = ["odd"]

    elif "even" in text:

        semesters = ["even"]

    else:

        semesters = ["odd", "even"]

    st.markdown("### Download JUET Academic Calendar")

    for semester in semesters:

        try:

            response = requests.get(

                f"{st.session_state.api_url.rstrip('/')}"

                f"/documents/academic-calendar/{semester}",

                timeout=REQUEST_TIMEOUT,

            )

            response.raise_for_status()

            filename = (

                "JUET_Odd_Semester_Calendar_2026-27.pdf"

                if semester == "odd"

                else "JUET_Even_Semester_Calendar_2027.pdf"

            )

            st.download_button(

                label=f"Download {semester.title()} Semester PDF",

                data=response.content,

                file_name=filename,

                mime="application/pdf",

                key=f"calendar_download_{semester}_{st.session_state.thread_id}",

            )

        except requests.RequestException as error:

            st.error(f"Calendar download failed: {error}")

def refresh_conversations():

    if not st.session_state.user_id:

        return

    result = api_request(

        "GET",

        f"/users/{st.session_state.user_id}/conversations",

    )

    st.session_state.conversations = result.get("conversations", [])

def create_new_conversation():

    result = api_request(

        "POST",

        "/conversations",

        json={

            "user_id": st.session_state.user_id,

            "title": "New chat",

        },

    )

    st.session_state.thread_id = result["thread_id"]

    st.session_state.messages = [

        {"role": "assistant", "content": WELCOME_MESSAGE}

    ]

    st.session_state.last_error = None

    refresh_conversations()

def initialize_user_and_thread():

    """Persist the anonymous user ID in the browser URL across refreshes."""

    user_id = st.query_params.get("uid")

    if not user_id:

        user_id = str(uuid.uuid4())

        st.query_params["uid"] = user_id

    st.session_state.user_id = user_id

    api_request(

        "POST",

        "/users/anonymous",

        json={"user_id": user_id},

    )

    if not st.session_state.thread_id:

        create_new_conversation()

    else:

        refresh_conversations()

def load_conversation(thread_id):
# Do not cancel generation in another conversation. The backend runs it# independently and stores the completed answer in SQLite.
    result = api_request(

        "GET",

        f"/users/{st.session_state.user_id}/conversations/{thread_id}",

    )

    st.session_state.thread_id = thread_id

    st.session_state.messages = [

        {

            "role": message["role"],

            "content": message["content"],

        }

        for message in result.get("messages", [])

    ]

    if not st.session_state.messages:

        st.session_state.messages = [

            {"role": "assistant", "content": WELCOME_MESSAGE}

        ]

    st.session_state.last_error = None

def delete_conversation(thread_id):

    api_request(

        "DELETE",

        f"/users/{st.session_state.user_id}/conversations/{thread_id}",

    )

    if st.session_state.thread_id == thread_id:

        st.session_state.thread_id = None

        st.session_state.messages = [

            {"role": "assistant", "content": WELCOME_MESSAGE}

        ]

        create_new_conversation()

    else:

        refresh_conversations()

def start_new_chat():
# Switching chats never cancels a generation running in another thread.
    create_new_conversation()

    st.session_state.pending_question = None

    st.session_state["_stream_answer"] = ""

def start_chat_generation(question):

    """Start generation on the API worker and return immediately to Streamlit."""

    request_id = str(uuid.uuid4())

    payload = {

        "question": question.strip(),

        "user_id": st.session_state.user_id,

        "thread_id": st.session_state.thread_id,

        "request_id": request_id,

        "semester": None if st.session_state.semester.lower() == "none" else st.session_state.semester.lower(),

        "audience": None if st.session_state.audience.lower() == "none" else st.session_state.audience.lower(),

    }

    api_request("POST", "/chat/start", json=payload)

    st.session_state.active_request_id = request_id

    st.session_state["_last_polled_thread_id"] = st.session_state.thread_id

    st.session_state["_last_polled_status"] = "generating"

    refresh_conversations()
# ---------------------------------------------------------# Initialize anonymous user and current thread# ---------------------------------------------------------
try:

    initialize_user_and_thread()

except requests.exceptions.ConnectionError:

    st.error(

        "I couldn't connect to the JUET API. Start the FastAPI server "

        "and check that the FastAPI server is running."

    )

    st.stop()

except Exception as error:

    st.error(f"Unable to initialize chat history: {error}")

    st.stop()
# ---------------------------------------------------------# Background-generation helpers# ---------------------------------------------------------
def fetch_thread_state(thread_id):

    """Fetch chat messages and job status in one backend request."""

    result = api_request(

        "GET",

        f"/users/{st.session_state.user_id}/conversations/{thread_id}/state",

    )

    messages = [

        {"role": item["role"], "content": item["content"]}

        for item in result.get("messages", [])

    ]

    return result, messages

def fetch_thread_status(thread_id):

    """Backward-compatible helper for any existing status-only call sites."""

    return api_request(

        "GET",

        f"/users/{st.session_state.user_id}/conversations/{thread_id}/status",

    )

def fetch_thread_messages(thread_id):

    """Backward-compatible helper for any existing messages-only call sites."""

    result = api_request(

        "GET",

        f"/users/{st.session_state.user_id}/conversations/{thread_id}",

    )

    return [

        {"role": item["role"], "content": item["content"]}

        for item in result.get("messages", [])

    ]

def iter_stream_events(payload, api_url):
    """Read backend SSE events. This function runs in a worker thread."""
    url = api_url.rstrip("/") + "/chat/stream"
    response = requests.post(
        url,
        json=payload,
        stream=True,
        timeout=(10, REQUEST_TIMEOUT),
        headers={"Accept": "text/event-stream", "Cache-Control": "no-cache"},
    )
    try:
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            raise RuntimeError(f"API returned {response.status_code}: {detail}")

        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            if not line.startswith("data:"):
                continue
            try:
                yield json.loads(line[5:].strip())
            except json.JSONDecodeError:
                logging.warning("Skipping malformed SSE event: %r", line[:200])
    finally:
        response.close()


def submit_pending_question(question):
    """Stream SSE tokens through Streamlit's native write_stream renderer."""
    question = (question or "").strip()
    if not question:
        return
    if not st.session_state.user_id or not st.session_state.thread_id:
        st.error("Chat is not ready. Please create a new conversation.")
        return

    payload = {
        "question": question,
        "user_id": st.session_state.user_id,
        "thread_id": st.session_state.thread_id,
        "request_id": str(uuid.uuid4()),
        "semester": None if st.session_state.semester.lower() == "none" else st.session_state.semester.lower(),
        "audience": None if st.session_state.audience.lower() == "none" else st.session_state.audience.lower(),
    }
    st.session_state.last_error = None
    st.session_state["last_sources"] = []

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        event_queue = queue.Queue()
        api_url = st.session_state.api_url

        def stream_reader():
            try:
                for event in iter_stream_events(payload, api_url):
                    event_queue.put(("event", event))
            except Exception as exc:
                event_queue.put(("exception", exc))
            finally:
                event_queue.put(("finished", None))

        threading.Thread(target=stream_reader, daemon=True).start()

        pending_events = []
        stream_finished = False
        answer_parts = []
        started_at = time.monotonic()
        stream_error = None

        def get_next_event(timeout=0.1):
            nonlocal stream_finished
            if pending_events:
                return pending_events.pop(0)
            if stream_finished:
                return None
            try:
                kind, value = event_queue.get(timeout=timeout)
            except queue.Empty:
                return "waiting"
            if kind == "finished":
                stream_finished = True
                return None
            if kind == "exception":
                raise value
            return value

        try:
            with st.status("Generating your answer...", state="running", expanded=False) as status:
                # OLD (replaced): buffered SSE events for a fixed 3.5 s before
                # rendering anything, which delayed the first visible token.
                # while time.monotonic() - started_at < 3.5:
                #     item = get_next_event(timeout=0.1)
                #     if item not in (None, "waiting"):
                #         pending_events.append(item)
                #     elif stream_finished:
                #         time.sleep(0.05)
                # status.update(label="Finalizing your answer...", state="running", expanded=False)
                # NEW: tokens are flushed to the UI the moment they arrive;
                # the status label flips on the first token inside token_generator().

                def token_generator():
                    first_token = True
                    while pending_events or not stream_finished:
                        event = get_next_event(timeout=0.1)
                        if event in (None, "waiting"):
                            continue
                        name = event.get("event")
                        if name == "token":
                            token = event.get("token", "")
                            if token:
                                if first_token:
                                    first_token = False
                                    status.update(label="Streaming your answer...", state="running", expanded=False)
                                answer_parts.append(str(token))
                                # st.write_stream flushes each yielded chunk to the UI.
                                yield str(token)
                        elif name == "sources":
                            st.session_state["last_sources"] = event.get("sources", [])
                        elif name == "error":
                            raise RuntimeError(event.get("message", "Answer generation failed."))
                        elif name == "cancelled":
                            raise RuntimeError("Generation was cancelled.")

                streamed_text = st.write_stream(token_generator())
                answer = "".join(answer_parts).strip() or str(streamed_text or "").strip()
                if answer:
                    status.update(label="Answer ready", state="complete", expanded=False)
                else:
                    status.update(label="No answer was generated", state="error", expanded=True)
                    st.caption("No response text was received.")

        except Exception as error:
            stream_error = error
            st.session_state.last_error = str(error)
            st.error(f"Unable to stream the answer: {error}")

        sources = st.session_state.get("last_sources") or []
        if sources:
            with st.expander("Sources used", expanded=False):
                for index, source in enumerate(sources, start=1):
                    if not isinstance(source, dict):
                        st.write(f"{index}. {source}")
                        continue
                    document = source.get("document") or source.get("source") or "JUET document"
                    section = source.get("section")
                    page = source.get("page")
                    details = " · ".join(str(value) for value in (section, f"Page {page}" if page is not None else None) if value)
                    st.markdown(f"**{index}. {document}**")
                    if details:
                        st.caption(details)

    # Keep the existing persisted conversation/history flow intact.
    try:
        result = api_request(
            "GET",
            f"/users/{st.session_state.user_id}/conversations/{st.session_state.thread_id}",
        )
        st.session_state.messages = [
            {"role": item["role"], "content": item["content"]}
            for item in result.get("messages", [])
        ]
        refresh_conversations()
    except Exception as error:
        st.warning(f"Answer streamed, but chat history could not refresh: {error}")


# ---------------------------------------------------------
# Sidebar - original JUET Assistant layout and conversation history
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="juet-brand">JUET Assistant</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="juet-subtitle">College information assistant</div>',
        unsafe_allow_html=True,
    )

    if st.button("＋  New chat", use_container_width=True, type="primary"):
        try:
            start_new_chat()
            st.rerun()
        except Exception as error:
            st.error(f"Unable to create a new chat: {error}")

    st.divider()
    st.markdown("**Conversation settings**")
    st.session_state.semester = st.selectbox(
        "Semester filter",
        ["None", "Odd", "Even"],
        index=["None", "Odd", "Even"].index(st.session_state.semester),
        help="Choose None to let the assistant search without a semester filter.",
    )
    st.session_state.audience = st.selectbox(
        "Audience filter",
        ["None", "Students", "Faculty"],
        index=["None", "Students", "Faculty"].index(st.session_state.audience),
        help="Choose None to search for information for all audiences.",
    )

    st.divider()
    st.markdown("**Recent chats**")
    try:
        refresh_conversations()
        if not st.session_state.conversations:
            st.caption("Your saved conversations will appear here.")
        else:
            for conversation in st.session_state.conversations:
                thread_id = conversation["thread_id"]
                label = conversation.get("title") or "New chat"
                # OLD: col1, col2 = st.columns([5, 1])
                col1, col2, col3 = st.columns([4, 1, 1])  # NEW: + rename column
                with col1:
                    is_active = thread_id == st.session_state.thread_id
                    is_generating = bool(conversation.get("is_generating", False))
                    button_label = ("⏳ " if is_generating else "") + label
                    if st.button(
                        button_label,
                        key=f"conversation_{thread_id}",
                        use_container_width=True,
                        type="primary" if is_active else "secondary",
                    ):
                        try:
                            load_conversation(thread_id)
                            st.rerun()
                        except Exception as error:
                            st.error(f"Unable to open conversation: {error}")
                with col2:
                    # NEW (UI enhancement): rename a conversation in place.
                    with st.popover("✏️", help="Rename conversation"):
                        new_title = st.text_input(
                            "New title",
                            value=label,
                            key=f"rename_input_{thread_id}",
                        )
                        if st.button("Save", key=f"rename_save_{thread_id}"):
                            try:
                                api_request(
                                    "PATCH",
                                    f"/users/{st.session_state.user_id}"
                                    f"/conversations/{thread_id}",
                                    json={
                                        "user_id": st.session_state.user_id,
                                        "title": new_title,
                                    },
                                )
                                refresh_conversations()
                                st.rerun()
                            except Exception as error:
                                st.error(f"Rename failed: {error}")
                with col3:
                    if st.button(
                        "✕",
                        key=f"delete_{thread_id}",
                        help="Delete conversation",
                    ):
                        try:
                            delete_conversation(thread_id)
                            st.rerun()
                        except Exception as error:
                            st.error(f"Unable to delete conversation: {error}")
    except Exception as error:
        st.error(f"Unable to load conversations: {error}")

    st.divider()
    if st.button("Clear current chat", use_container_width=True):
        try:
            # Start a fresh thread; the previous thread remains in history.
            start_new_chat()
            st.rerun()
        except Exception as error:
            st.error(f"Unable to clear current chat: {error}")

    # ---------------------------------------------------------
    # NEW (Long-term memory UI): transparent, user-controllable memory panel
    # ---------------------------------------------------------
    with st.expander("🧠 What I remember about you"):
        try:
            memory = api_request(
                "GET",
                f"/users/{st.session_state.user_id}/memory",
            ).get("memory", {})
            if memory:
                for mem_key, mem_value in memory.items():
                    st.markdown(
                        f"- **{mem_key.replace('_', ' ').title()}:** {mem_value}"
                    )
                if st.button("Forget everything", key="clear_memory"):
                    api_request(
                        "DELETE",
                        f"/users/{st.session_state.user_id}/memory",
                    )
                    st.rerun()
            else:
                st.caption(
                    'Nothing saved yet. Tell me things like '
                    '"My name is ..." or "I am in 2nd year".'
                )
        except Exception as error:
            st.caption(f"Memory unavailable: {error}")

    # NEW (UI enhancement): export the current chat as Markdown.
    transcript = "\n\n".join(
        f"**{message['role'].title()}:** {message['content']}"
        for message in st.session_state.messages
    )
    st.download_button(
        "⬇️ Export current chat (.md)",
        data=transcript,
        file_name="juet_chat.md",
        mime="text/markdown",
        use_container_width=True,
        key="export_chat",
    )

    st.caption(
        "JUET Assistant provides answers from the available university documents."
    )

# ---------------------------------------------------------
# Main chat area
# ---------------------------------------------------------
st.markdown("## JUET College Assistant")
st.caption(
    "Ask about admissions, academics, placements, campus facilities, "
    "examinations, and student services."
)

def render_active_chat():

    """Poll only the selected thread; other threads keep generating on backend."""

    thread_id = st.session_state.thread_id

    if not thread_id:

        return

    try:

        status, messages = fetch_thread_state(thread_id)

        st.session_state.messages = messages
# Refresh the sidebar only when the active thread changes state.# This avoids an additional conversations-list request every poll.
        previous_thread = st.session_state.get("_last_polled_thread_id")

        previous_status = st.session_state.get("_last_polled_status")

        current_status = status.get("status")

        if previous_thread != thread_id or previous_status != current_status:

            refresh_conversations()

            st.session_state["_last_polled_thread_id"] = thread_id

            st.session_state["_last_polled_status"] = current_status

    except Exception as error:

        st.error(f"Unable to refresh this conversation: {error}")

        return

    has_user_messages = any(message["role"] == "user" for message in messages)

    if not has_user_messages:

        with st.container(border=True):

            st.markdown("### 👋 Welcome to JUET Assistant!")

            st.markdown(

                "Your campus companion is here to make university life a little easier. "

                "Ask me about academics, admissions, placements, or the facilities and "

                "services available at JUET. I'll help you find the information you need."

            )

            st.markdown("**Here's what I can help you explore:**")

            st.markdown(

                "- 🎓 **Admissions & academics** — programmes, eligibility and courses\n"

                "- 📅 **Examinations & calendars** — schedules and important academic dates\n"

                "- 💼 **Placements & careers** — placement information and opportunities\n"

                "- 🏫 **Campus life** — facilities, library and student services"

            )

            st.markdown("**What would you like to know today?** 😊")

        st.markdown("#### ✨ Try asking")

        suggestions = [

            "What are the admission requirements at JUET?",

            "Tell me about JUET placements.",

            "What academic facilities are available?",

            "When does the odd semester start?",

        ]

        columns = st.columns(2)

        for index, suggestion in enumerate(suggestions):

            with columns[index % 2]:

                if st.button(suggestion, key=f"suggestion_{thread_id}_{index}", use_container_width=True):

                    submit_pending_question(suggestion)

                    st.rerun()

    last_user_question = None

    for message in messages:

        role = message.get("role")

        content = message.get("content", "")

        with st.chat_message(role):

            st.markdown(content)

            if role == "assistant" and last_user_question:

                render_calendar_download(last_user_question)

            if role == "user":

                last_user_question = content

                continue

            if role != "assistant" or not last_user_question:

                continue
# The backend may expose a partially generated answer while polling.# Only classify a completed response.
            if status.get("status") == "generating":

                continue

            try:

                record_id = save_pending(

                    question=last_user_question,

                    bot_answer=content,

                    user_id=st.session_state.user_id,

                    thread_id=thread_id,

                )

                if not record_id:

                    continue

                record = find_record(last_user_question, content, thread_id)

                if not record:

                    continue

                if record.get("status") == "resolved":

                    st.caption("Correct answer saved to JSON.")

                    continue

                with st.expander("Add Correct Answer", expanded=True):

                    with st.form(key=f"answer_form_{record_id}"):

                        correct_answer = st.text_area(

                            "Enter the verified answer",

                            key=f"manual_answer_{record_id}",

                            height=120,

                        )

                        submitted = st.form_submit_button("Save Answer")

                        if submitted:

                            if not correct_answer.strip():

                                st.warning("Please enter an answer.")

                            else:

                                resolve_record(record_id, correct_answer)

                                st.success("Answer saved to JSON!")

                                st.rerun()

            except (OSError, ValueError, json.JSONDecodeError) as error:

                st.error(f"Could not update unanswered query JSON: {error}")

    if status.get("status") == "generating":
        # OLD: st.status("Generating your answer...", state="running", expanded=False)
        # NEW (Streaming UX): progress indicator plus a working Stop button
        # wired to the new backend /chat/cancel endpoint.
        col_status, col_stop = st.columns([5, 1])
        with col_status:
            st.status("Generating your answer...", state="running", expanded=False)
        with col_stop:
            if st.button("⏹ Stop", key=f"stop_{thread_id}"):
                try:
                    api_request(
                        "POST",
                        "/chat/cancel",
                        json={
                            "user_id": st.session_state.user_id,
                            "thread_id": thread_id,
                        },
                    )
                    st.rerun()
                except Exception as error:
                    st.error(f"Unable to stop generation: {error}")

    elif status.get("status") == "failed":

        st.error(status.get("error") or "Answer generation failed. Please try again.")

render_active_chat()

prompt = st.chat_input("Message JUET Assistant...")

if prompt and prompt.strip():

    submit_pending_question(prompt)

    st.rerun()
