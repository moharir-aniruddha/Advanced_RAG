import streamlit as st
import requests
import uuid
import os

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Corporate AI Assistant", page_icon="🤖")

# --- SESSION INITIALIZATION ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


@st.fragment(run_every=2)
def upload_status():
    """Polls the background upload job; reruns only this fragment until the
    job finishes, then triggers a full rerun to refresh the document list."""
    job = st.session_state.get("upload_job")
    if not job:
        return

    try:
        resp = requests.get(f"{BACKEND_URL}/upload/{job['id']}", timeout=10)
    except Exception as e:
        st.warning(f"Waiting for the backend... ({e})")
        return

    if resp.status_code == 404:
        st.session_state.upload_notice = (
            "error", f"Lost track of '{job['name']}' (the server may have restarted). Please upload it again."
        )
    else:
        body = resp.json()
        status = body.get("status")
        if status in ("queued", "running"):
            progress = body.get("progress") or {}
            stage = progress.get("stage") or status
            total = progress.get("chunks_total") or 0
            done = progress.get("chunks_done") or 0
            if total and stage in ("storing", "finalizing"):
                st.progress(min(done / total, 1.0), text=f"{job['name']}: {stage} {done}/{total} chunks")
            else:
                st.info(f"{job['name']}: {stage}...")
            return
        if status == "done":
            result = body.get("result") or {}
            chunks = result.get("chunks", 0)
            if result.get("skipped"):
                st.session_state.upload_notice = (
                    "success", f"{job['name']} is already ingested, skipped ({chunks} chunks stored)"
                )
            else:
                st.session_state.upload_notice = ("success", f"{chunks} chunks stored ({job['name']})")
        else:
            st.session_state.upload_notice = (
                "error", f"Upload failed: {body.get('error') or 'unknown error'}"
            )

    del st.session_state["upload_job"]
    st.rerun()


# --- SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Control Panel")

    # 1. Ingestion Section
    st.header("Data Ingestion")
    url_input = st.text_area("Enter URLs (one per line)", placeholder="https://example.com")

    if st.button("🚀 Train on URLs", use_container_width=True):
        urls = [u.strip() for u in url_input.split("\n") if u.strip()]
        if urls:
            with st.spinner("Analyzing documents..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/ingest",
                        json={"urls": urls},
                        timeout=120
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        chunks = data.get("chunks", 0)
                        failed = data.get("failed", [])
                        st.success(f"{chunks} chunks stored, {len(failed)} URLs failed.")
                        if failed:
                            with st.expander("Failed URLs"):
                                for f in failed:
                                    st.write(f"- {f.get('url')}: {f.get('reason')}")
                    else:
                        detail = resp.json().get("detail", "Ingestion failed.")
                        if isinstance(detail, dict):
                            failed = detail.get("failed", [])
                            st.error(f"{detail.get('message', 'Ingestion failed.')} (0 chunks stored, {len(failed)} URLs failed)")
                            if failed:
                                with st.expander("Failed URLs"):
                                    for f in failed:
                                        st.write(f"- {f.get('url')}: {f.get('reason')}")
                        else:
                            st.error(f"Ingestion failed: {detail}")
                except requests.exceptions.Timeout:
                    st.error("Ingestion timed out.")
                except Exception as e:
                    st.error(f"Connection Error: {e}")

    st.divider()

    # PDF upload
    st.header("PDF Upload")
    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])

    upload_busy = "upload_job" in st.session_state
    if st.button("📄 Upload", use_container_width=True, disabled=uploaded_pdf is None or upload_busy):
        with st.spinner("Uploading PDF..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/upload",
                    files={"file": (uploaded_pdf.name, uploaded_pdf.getvalue(), "application/pdf")},
                    timeout=120
                )
                if resp.status_code in (200, 202):
                    body = resp.json()
                    st.session_state.upload_job = {"id": body["job_id"], "name": body.get("filename", uploaded_pdf.name)}
                    st.rerun()
                else:
                    detail = resp.json().get("detail", "Upload failed.")
                    if isinstance(detail, dict):
                        detail = detail.get("message", "Upload failed.")
                    st.error(f"Upload failed: {detail}")
            except requests.exceptions.Timeout:
                st.error("Upload timed out.")
            except Exception as e:
                st.error(f"Connection Error: {e}")

    notice = st.session_state.pop("upload_notice", None)
    if notice:
        (st.success if notice[0] == "success" else st.error)(notice[1])

    if "upload_job" in st.session_state:
        upload_status()

    # Ingested documents, each with a delete button
    st.subheader("Ingested documents")
    try:
        stats = requests.get(f"{BACKEND_URL}/stats", timeout=10).json()
        documents = stats.get("documents") or [
            {"source": s, "source_type": None} for s in stats.get("sources", [])
        ]
    except Exception:
        documents = None
        st.caption("Could not load the document list.")

    if documents == []:
        st.caption("No documents ingested yet.")
    documents = documents or []

    for i, doc in enumerate(documents):
        name_col, delete_col = st.columns([5, 1])
        icon = "📄" if doc.get("source_type") == "pdf" else "🌐"
        name_col.caption(f"{icon} {doc['source']}")
        if delete_col.button("✕", key=f"delete_doc_{i}", help=f"Delete {doc['source']}"):
            try:
                resp = requests.delete(
                    f"{BACKEND_URL}/documents",
                    params={"source": doc["source"]},
                    timeout=30
                )
                if resp.status_code == 200:
                    st.rerun()
                else:
                    st.error("Failed to delete the document.")
            except Exception as e:
                st.error(f"Error connecting to backend: {e}")

    st.divider()

    # 2. System Management (The Clear Feature)
    st.header("System Management")
    if st.button("🗑️ Wipe Knowledge Base", help="Deletes all ingested data and chat history", use_container_width=True):
        with st.spinner("Clearing system..."):
            try:
                resp = requests.post(f"{BACKEND_URL}/clear")
                if resp.status_code == 200:
                    # Clear local UI state immediately
                    st.session_state.messages = []
                    # Generate a new session ID for a fresh start
                    st.session_state.session_id = str(uuid.uuid4())
                    st.success("System Reset Complete!")
                    # Refresh the page to show empty chat
                    st.rerun()
                else:
                    st.error("Failed to clear database.")
            except Exception as e:
                st.error(f"Error connecting to backend: {e}")

# --- MAIN CHAT INTERFACE ---
st.title("🤖 Advanced RAG Bot")
st.markdown("Interact with your web documentation in real-time.")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input Logic
if prompt := st.chat_input("Ask me anything about the ingested docs..."):
    # Add user message to UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call FastAPI Backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                payload = {"session_id": st.session_state.session_id, "query": prompt}
                response = requests.post(
                    f"{BACKEND_URL}/chat",
                    json=payload,
                    timeout=60
                )

                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "No answer received.")
                    sources = data.get("sources", [])
                    citations = data.get("citations", [])
                    timings = data.get("timings")

                    # Display Answer
                    st.markdown(answer)

                    # Display Sources if they exist
                    if citations or sources:
                        with st.expander("View Sources"):
                            if citations:
                                shown = []
                                for c in citations:
                                    label = c.get("source", "Unknown")
                                    if c.get("page") is not None:
                                        label += f" (page {c['page']})"
                                    if label not in shown:
                                        shown.append(label)
                                for label in shown:
                                    st.write(f"- {label}")
                            else:
                                for s in sources:
                                    st.write(f"- {s}")

                    # Display timing breakdown if present
                    if timings:
                        with st.expander("Details"):
                            for key, value in timings.items():
                                st.write(f"- {key}: {value} ms")

                    # Update history
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                else:
                    st.error(f"Backend Error (Status {response.status_code})")
            except Exception as e:
                st.error(f"Failed to reach backend: {e}")

# Custom Styling
st.markdown("""
    <style>
    .stChatMessage { border-radius: 15px; padding: 10px; margin-bottom: 10px; }
    .stMarkdown p { font-size: 1.1rem; line-height: 1.6; }
    </style>
    """, unsafe_allow_html=True)