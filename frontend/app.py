"""
Streamlit frontend for the Multimodal Document Ingestion System.

Provides an interactive UI for uploading documents and asking
questions with real-time feedback on processing strategy.
"""

from __future__ import annotations

import time

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Document Ingestion & Q&A",
    page_icon="📄",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")
    api_url = st.text_input("API URL", value=API_BASE)
    st.divider()

    st.markdown("### Supported File Types")
    st.markdown(
        """
        - 📄 **PDF** (native & scanned)
        - 📝 **Word** (.docx)
        - 🖼️ **Images** (.png, .jpg, .jpeg)
        """
    )

    st.divider()
    st.markdown("### System Info")
    # Health check
    try:
        resp = requests.get(f"{api_url}/api/health", timeout=3)
        if resp.status_code == 200:
            health = resp.json()
            st.success(f"API: {health['status']}")
            minio_status = "✅ Connected" if health.get("minio_connected") else "⚠️ Local fallback"
            st.info(f"Storage: {minio_status}")
        else:
            st.error("API unreachable")
    except requests.ConnectionError:
        st.error("Cannot connect to API. Is the server running?")
    except Exception as e:
        st.warning(f"Health check failed: {e}")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
st.title("📄 Multimodal Document Ingestion & Q&A")
st.markdown(
    "Upload a document (PDF, DOCX, PNG, JPG) and ask questions about its content. "
    "The system automatically selects the optimal parsing and context strategy."
)

# ---------------------------------------------------------------------------
# Upload & Query
# ---------------------------------------------------------------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1️⃣ Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "docx", "png", "jpg", "jpeg"],
        help="Max 50 MB. Supported: PDF, DOCX, PNG, JPG.",
    )

    if uploaded_file:
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        st.info(
            f"**{uploaded_file.name}** — {file_size_mb:.2f} MB — "
            f"Type: `{uploaded_file.type}`"
        )

with col2:
    st.subheader("2️⃣ Ask a Question")
    query = st.text_area(
        "Your question about the document:",
        placeholder="e.g., What are the key findings in this report?",
        height=120,
    )

# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------
st.divider()

if st.button("🚀 Process & Answer", type="primary", use_container_width=True):
    if not uploaded_file:
        st.error("Please upload a file first.")
    elif not query or not query.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Processing document..."):
            start_time = time.time()
            try:
                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/octet-stream",
                    )
                }
                data = {"query": query}

                response = requests.post(
                    f"{api_url}/api/query",
                    files=files,
                    data=data,
                    timeout=120,
                )

                elapsed = time.time() - start_time

                if response.status_code == 200:
                    result = response.json()

                    # ---- Answer ----
                    st.success(f"Processed in {elapsed:.1f}s")
                    st.subheader("💬 Answer")
                    st.markdown(result["answer"])

                    # ---- Metadata ----
                    st.divider()
                    st.subheader("📊 Processing Details")

                    meta_col1, meta_col2, meta_col3, meta_col4 = st.columns(4)

                    with meta_col1:
                        st.metric("Context Strategy", result["context_strategy"])
                    with meta_col2:
                        st.metric("Token Count", f"{result['token_count']:,}")
                    with meta_col3:
                        chunks = result.get("chunks_used")
                        st.metric("Chunks Used", chunks if chunks else "N/A (direct)")
                    with meta_col4:
                        st.metric("Backend Time", f"{result['processing_time_ms']:.0f}ms")

                    # Expandable raw response
                    with st.expander("🔍 Raw API Response"):
                        st.json(result)

                elif response.status_code == 422:
                    detail = response.json().get("detail", "Validation error")
                    st.error(f"**Validation Error (422):** {detail}")
                elif response.status_code == 413:
                    st.error("**File Too Large (413):** File exceeds the 50 MB limit.")
                else:
                    st.error(
                        f"**Error ({response.status_code}):** "
                        f"{response.json().get('detail', response.text)}"
                    )

            except requests.ConnectionError:
                st.error(
                    "Cannot connect to the API server. "
                    "Please ensure the FastAPI backend is running on "
                    f"`{api_url}`."
                )
            except requests.Timeout:
                st.error("Request timed out. The document may be too large.")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

# ---------------------------------------------------------------------------
# Upload-only mode
# ---------------------------------------------------------------------------
st.divider()
with st.expander("📤 Upload Only (no query)"):
    st.markdown("Upload a file to validate and store it without asking a question.")
    upload_only_file = st.file_uploader(
        "Choose a file to upload",
        type=["pdf", "docx", "png", "jpg", "jpeg"],
        key="upload_only",
    )
    if st.button("Upload", key="upload_btn"):
        if upload_only_file:
            try:
                files = {
                    "file": (
                        upload_only_file.name,
                        upload_only_file.getvalue(),
                        upload_only_file.type or "application/octet-stream",
                    )
                }
                resp = requests.post(f"{api_url}/api/upload", files=files, timeout=30)
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(f"Uploaded! File ID: `{result['file_id']}`")
                    st.json(result)
                else:
                    st.error(f"Upload failed: {resp.json().get('detail', resp.text)}")
            except Exception as e:
                st.error(f"Error: {e}")
        else:
            st.warning("Select a file first.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Multimodal Document Ingestion System v1.0.0 — "
    "FastAPI + LiteLLM + MinIO + Streamlit"
)
