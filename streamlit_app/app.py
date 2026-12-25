from __future__ import annotations

import logging
import sys
from typing import Any

import streamlit as st

from api_client import APIError, DocumentQAClient, logger as upload_logger
from config import load_config

if not upload_logger.handlers:
    _upload_log_handler = logging.StreamHandler(sys.stderr)
    _upload_log_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    upload_logger.addHandler(_upload_log_handler)
upload_logger.propagate = False


st.set_page_config(page_title="LLM Document Q&A", page_icon="📄", layout="wide")

st.markdown(
    """
    <style>
    .block-container {max-width: 1100px; padding-top: 2.2rem; padding-bottom: 3rem;}
    .hero {padding: 1.4rem 1.6rem; border: 1px solid #e6eaf0; border-radius: 16px;
           background: linear-gradient(120deg, #ffffff 0%, #f7f9fc 100%); margin-bottom: 1.4rem;}
    .eyebrow {color: #52627a; font-size: .8rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase;}
    .hint {color: #667085; font-size: .94rem;}
    [data-testid="stMetric"] {background: #f7f9fc; border: 1px solid #e6eaf0; padding: 12px 16px; border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


try:
    streamlit_secrets = st.secrets
except Exception:
    streamlit_secrets = None
config = load_config(streamlit_secrets)
backend_url = config.backend_api_url
client = DocumentQAClient(backend_url, config.backend_api_key)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Retrieval-Augmented Generation · PDF demo</div>
      <h1 style="margin:.35rem 0">LLM Document Q&amp;A</h1>
      <p style="margin:0;color:#52627a">Upload a PDF, find relevant passages, and ask questions grounded in your documents.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=30, show_spinner=False)
def _check_status(url: str) -> tuple[str, str]:
    status_client = DocumentQAClient(url, timeout=(3.0, 5.0))
    try:
        health = status_client.health()
        health_state = "Online" if health.get("status") == "ok" else "Check failed"
    except APIError as error:
        if error.category in {"unreachable", "timeout"}:
            health_state = "Unreachable"
        elif error.status_code is not None:
            health_state = f"Check failed (HTTP {error.status_code})"
        else:
            health_state = "Check failed"
    try:
        readiness = status_client.readiness()
        database_state = "Ready" if readiness.get("status") == "ready" else "Not ready"
    except APIError as error:
        if error.category in {"unreachable", "timeout"}:
            database_state = "Check unavailable"
        elif error.status_code == 503:
            database_state = "Not ready"
        elif error.status_code is not None:
            database_state = f"Check failed (HTTP {error.status_code})"
        else:
            database_state = "Check failed"
    return health_state, database_state


with st.sidebar:
    st.markdown("### Service status")
    if not config.backend_url_valid:
        health_state, database_state = "Invalid URL configuration", "Not checked"
    else:
        health_state, database_state = _check_status(backend_url)
    health_icon = "🟢" if health_state == "Online" else "🔴" if health_state == "Unreachable" else "🟠"
    db_icon = "🟢" if database_state == "Ready" else "🔴" if database_state == "Not ready" else "⚪"
    st.markdown(f"{health_icon} API liveness: **{health_state}**")
    st.markdown(f"{db_icon} Database readiness: **{database_state}**")
    st.caption("These public status checks do not use the API key.")
    st.divider()
    st.markdown("### How to try it")
    st.markdown("1. Upload a text-based PDF.\n2. Ask a question or search for a passage.\n3. Review the returned answer and source references.")

if not config.backend_url_valid:
    st.error("Backend URL configuration is invalid. Set BACKEND_API_URL to an absolute HTTP or HTTPS URL.")
elif not config.has_api_key:
    st.error("Backend API key is missing. The site owner must configure BACKEND_API_KEY in Streamlit secrets or the server environment.")

st.info("This portfolio demo uses a shared document library. Please upload only documents you are comfortable sharing with other demo visitors.", icon="🔒")

upload_tab, documents_tab, ask_tab, search_tab = st.tabs(
    ["📄  Upload PDF", "📚  Uploaded documents", "💬  Ask a question", "🔎  Search passages"]
)

with upload_tab:
    st.subheader("Add a document")
    st.write("Upload a text-based PDF up to 10 MiB. Scanned PDFs need OCR and are not supported by this API.")
    upload = st.file_uploader("Choose a PDF", type=["pdf"], help="Maximum file size: 10 MiB.", key="pdf_upload", max_upload_size=10)
    if upload is not None:
        data = upload.getvalue()
        col_name, col_size = st.columns([3, 1])
        col_name.markdown(f"**Selected:** {upload.name}")
        col_size.metric("File size", f"{len(data) / (1024 * 1024):.2f} MiB")
        if st.button("Upload document", type="primary", disabled=not config.protected_actions_ready, use_container_width=True):
            upload_logger.info(
                "event=pdf_upload_button_activated backend_url_present=%s backend_url_valid=%s",
                bool(backend_url),
                config.backend_url_valid,
            )
            with st.spinner("Uploading and processing the PDF…"):
                try:
                    result = client.upload_pdf(upload.name, data, upload.type or "application/pdf")
                except APIError as error:
                    st.error(error.message)
                else:
                    st.session_state["last_upload"] = result
                    st.success(f"{result.get('filename', upload.name)} was processed successfully.")
                    st.json(result)
    if upload is not None and len(upload.getvalue()) > 10 * 1024 * 1024:
        st.warning("This file exceeds the 10 MiB limit and cannot be uploaded.")


with documents_tab:
    st.subheader("Uploaded documents")
    st.write("Review the shared document library and remove a document when it is no longer needed.")
    deleted_name = st.session_state.pop("document_delete_success", None)
    if deleted_name:
        st.success(f"{deleted_name} was deleted.")
    if st.session_state.pop("clear_document_admin_key", False):
        st.session_state.pop("document_admin_key", None)

    try:
        documents = client.list_documents()
    except APIError as error:
        st.error(error.message)
    else:
        if not documents:
            st.info("No documents have been uploaded yet.")
        else:
            for document in documents:
                document_id = document.get("id")
                filename = document.get("filename") or "Uploaded PDF"
                created_at = document.get("created_at")
                chunk_count = document.get("chunk_count")
                with st.container(border=True):
                    details, action = st.columns([5, 1])
                    with details:
                        st.markdown(f"**{filename}**")
                        metadata = []
                        if created_at:
                            metadata.append(f"Uploaded {created_at}")
                        if isinstance(chunk_count, int):
                            metadata.append(f"{chunk_count} chunks")
                        st.caption(" · ".join(metadata) if metadata else "Document metadata unavailable")

                    pending_id = st.session_state.get("pending_document_delete_id")
                    if pending_id == document_id:
                        st.warning(f"Delete **{filename}** and all of its chunks?")
                        admin_key = st.text_input(
                            "Administrator deletion key",
                            type="password",
                            key="document_admin_key",
                            help="The backend checks this key; it is not stored in the app source.",
                        )
                        confirm, cancel = st.columns(2)
                        if confirm.button(
                            "Confirm delete", key=f"confirm_delete_{document_id}", type="primary"
                        ):
                            try:
                                client.delete_document(document_id, admin_key)
                            except APIError as error:
                                st.error(error.message)
                            else:
                                st.session_state.pop("pending_document_delete_id", None)
                                st.session_state["clear_document_admin_key"] = True
                                st.session_state["document_delete_success"] = filename
                                st.rerun()
                        if cancel.button("Cancel", key=f"cancel_delete_{document_id}"):
                            st.session_state.pop("pending_document_delete_id", None)
                            st.session_state["clear_document_admin_key"] = True
                            st.rerun()
                    elif action.button("Delete", key=f"delete_document_{document_id}"):
                        st.session_state["pending_document_delete_id"] = document_id
                        st.rerun()


def _render_sources(sources: Any) -> None:
    if not isinstance(sources, list) or not sources:
        st.caption("No source references were returned for this answer.")
        return
    for index, source in enumerate(sources, start=1):
        if not isinstance(source, dict):
            continue
        filename = source.get("filename") or "Uploaded document"
        document_id = source.get("document_id", "—")
        chunk_id = source.get("chunk_id", "—")
        chunk_index = source.get("chunk_index", "—")
        with st.container(border=True):
            st.markdown(f"**{index}. {filename}**")
            st.caption(f"Document {document_id} · Chunk {chunk_index} (ID {chunk_id})")


with ask_tab:
    st.subheader("Ask your documents")
    st.write("Ask a clear question. The API retrieves passages and returns an answer with source references.")
    with st.form("ask_form"):
        question = st.text_area("Your question", placeholder="What does the document say about…?", max_chars=2000, height=100)
        ask_k = st.slider("Maximum retrieved passages", min_value=1, max_value=20, value=5, key="ask_top_k")
        ask_submit = st.form_submit_button("Generate answer", type="primary", disabled=not config.protected_actions_ready)
    if ask_submit:
        if not question.strip():
            st.warning("Enter a question to continue.")
        else:
            with st.spinner("Searching documents and generating an answer…"):
                try:
                    result = client.ask(question.strip(), ask_k)
                except APIError as error:
                    st.error(error.message)
                else:
                    answer = result.get("answer")
                    sources = result.get("sources")
                    if not isinstance(answer, str) or not isinstance(sources, list):
                        st.error("The document service returned an unexpected answer format.")
                    else:
                        st.markdown("#### Answer")
                        if "could not find" in answer.casefold() or not sources:
                            st.info(answer)
                        else:
                            st.success(answer)
                        st.markdown("#### Source references")
                        _render_sources(sources)


with search_tab:
    st.subheader("Search document passages")
    st.write("Find relevant passages and compare their retrieval scores.")
    with st.form("search_form"):
        search_query = st.text_input("Search query", placeholder="Enter a topic, phrase, or question", max_chars=2000)
        search_k = st.slider("Results", min_value=1, max_value=20, value=5, key="search_top_k")
        search_submit = st.form_submit_button("Search passages", type="primary", disabled=not config.protected_actions_ready)
    if search_submit:
        if not search_query.strip():
            st.warning("Enter a search query to continue.")
        else:
            with st.spinner("Searching your document library…"):
                try:
                    result = client.search(search_query.strip(), search_k)
                except APIError as error:
                    st.error(error.message)
                else:
                    results = result.get("results")
                    if not isinstance(results, list):
                        st.error("The document service returned an unexpected search format.")
                    elif not results:
                        st.info("No relevant passages were found in the uploaded documents.")
                    else:
                        st.caption(f"{len(results)} passage(s) · {'Reranked' if result.get('reranked') else 'Not reranked'}")
                        for index, item in enumerate(results, start=1):
                            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                                continue
                            label = item.get("filename") or "Uploaded document"
                            with st.expander(f"{index}. {label} · Relevance {item.get('relevance_score', '—')}", expanded=index == 1):
                                st.write(item["text"])
                                st.caption(
                                    f"Document {item.get('document_id', '—')} · "
                                    f"Chunk {item.get('chunk_index', '—')} · "
                                    f"Similarity {item.get('similarity_score', '—')} · "
                                    f"Relevance {item.get('relevance_score', '—')}"
                                )

st.divider()
st.caption("Powered by the LLM Document Q&A API · PDF text extraction, semantic retrieval, reranking, and grounded answers")
