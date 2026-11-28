
import sys
import streamlit as st
from pathlib import Path

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.document_queries import (
    get_all_documents,
    delete_document,
    get_document_details
)

from rag.ingest import ingest_pdf
from agents.graph import run_research


# Page configuration - must be first Streamlit command
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-Agent AI Research Assistant")

st.markdown(
    "Upload research papers, ask questions, "
    "and get evidence-backed answers with automated fact-checking."
)


# =====================================
# 1. PDF UPLOAD
# =====================================

st.header("📄 Upload Research Paper")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)

if uploaded_file is not None:

    st.write("Selected file:", uploaded_file.name)

    if st.button("Upload and Process PDF"):

        upload_dir = PROJECT_ROOT / "data" / "raw"
        upload_dir.mkdir(parents=True, exist_ok=True)

        pdf_path = upload_dir / uploaded_file.name

        try:
            with open(pdf_path, "wb") as file:
                file.write(uploaded_file.getbuffer())

            with st.spinner(
                "Extracting text and generating embeddings..."
            ):

                document_id = ingest_pdf(
                    pdf_path=str(pdf_path),
                    title=uploaded_file.name,
                    source="Streamlit Upload"
                )

            st.session_state.pop("research_result", None)

            st.success("PDF processed successfully!")
            st.write("Document ID:", document_id)

            st.rerun()

        except Exception as e:
            st.error(f"PDF processing failed: {e}")



# =====================================
# 2. DOCUMENT LIBRARY
# =====================================

st.divider()
st.header("📚 Document Library")

documents = get_all_documents()

if documents:

    # Search and filter controls
    col1, col2 = st.columns(2)

    with col1:
        search_query = st.text_input(
            "🔎 Search Documents",
            placeholder="Enter document title..."
        )

    with col2:
        document_types = sorted({
            (doc.get("document_type") or "unknown").lower()
            for doc in documents
        })

        selected_type = st.selectbox(
            "Filter by Document Type",
            ["All"] + document_types
        )

    # Apply search filter
    filtered_documents = [
        doc for doc in documents
        if search_query.lower() in doc["title"].lower()
        and (
            selected_type == "All"
            or (doc.get("document_type") or "unknown").lower()
            == selected_type
        )
    ]

    st.caption(
        f"Showing {len(filtered_documents)} of {len(documents)} documents"
    )

    if filtered_documents:

        selected_document = st.selectbox(
            "Select a research paper",
            filtered_documents,
            format_func=lambda doc: (
                f"{doc['title']} (ID: {doc['id']})"
            ),
            key="selected_document"
        )

        selected_document_id = selected_document["id"]

        st.success(
            f"Selected: {selected_document['title']}"
        )

        # DOCUMENT DETAILS
        details = get_document_details(selected_document_id)

        if details:
            st.subheader("📋 Document Details")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Total Pages", details["total_pages"])

            with col2:
                st.metric("Total Chunks", details["total_chunks"])

            with col3:
                st.metric(
                    "Document Type",
                    details["document_type"].upper()
                )

            st.caption(
                f"Uploaded on: {details['created_at']}"
            )

        # DOCUMENT DELETE FEATURE
        confirm_delete = st.checkbox(
            f"I confirm that I want to delete "
            f"{selected_document['title']}"
        )

        if st.button(
            "🗑️ Delete Selected Document",
            disabled=not confirm_delete
        ):

            try:
                deleted = delete_document(selected_document_id)

                if deleted:
                    st.session_state.pop("research_result", None)
                    st.success("Document deleted successfully!")
                    st.rerun()
                else:
                    st.error("Document not found.")

            except Exception as e:
                st.error(f"Document deletion failed: {e}")

    else:
        selected_document = None
        selected_document_id = None

        st.warning("No documents match your search or filter.")

else:
    selected_document = None
    selected_document_id = None

    st.info("No documents available. Upload a PDF first.")


# =====================================
# 3. ASK QUESTIONS
# =====================================

st.divider()
st.header("💬 Ask Your Research Question")

if selected_document is not None:

    question = st.text_area(
        "Enter your question",
        placeholder="What is self-attention in Transformer models?"
    )

    if st.button("Generate Research Answer"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:
                with st.spinner(
                    "Research Agents are working... "
                    "This may take a little time."
                ):

                    result = run_research(
                        question=question,
                        document_id=selected_document_id,
                        top_k=5,
                        max_revisions=2
                    )

                    st.session_state["research_result"] = result

            except Exception as e:
                st.error(f"Research workflow failed: {e}")


    # =====================================
    # 4. DISPLAY RESEARCH ANSWER
    # =====================================

    if "research_result" in st.session_state:

        result = st.session_state["research_result"]

        st.divider()
        st.header("📝 Research Answer")

        st.markdown(result["final_answer"])


        # =====================================
        # 5. FACT CHECK RESULTS
        # =====================================

        st.divider()
        st.header("🔍 Automated Fact Checking")

        verification = result["verification"]

        if not verification:

            st.info("No factual claims were extracted.")

        else:

            for index, item in enumerate(verification, start=1):

                verdict = item.get(
                    "verdict",
                    "INSUFFICIENT"
                )

                with st.expander(
                    f"Claim {index}: {verdict}"
                ):

                    st.write(
                        "**Claim:**",
                        item.get("claim", "Not available")
                    )

                    st.write(
                        "**Verdict:**",
                        verdict
                    )

                    st.write(
                        "**Reason:**",
                        item.get("reason", "Not available")
                    )

                    sources = item.get("sources", [])

                    if sources:

                        st.write("**Supporting Sources:**")

                        for source in sources:

                            st.write(
                                f"- {source['document_title']} | "
                                f"Page {source['page_number']} | "
                                f"Chunk {source['chunk_id']}"
                            )

                    else:
                        st.write("No supporting source identified.")


        # =====================================
        # 6. REVISION SUMMARY
        # =====================================

        st.divider()
        st.header("🔄 Revision Summary")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Revisions Performed",
                result["revision_count"]
            )

        with col2:
            st.metric(
                "Verification Rounds",
                len(result["verification_history"])
            )

        if any(
            item.get("verdict") != "SUPPORTED"
            for item in verification
        ):

            st.warning(
                "Some claims remain unresolved. "
                "Please review the fact-check results."
            )

        else:

            st.success(
                "All final claims were marked SUPPORTED "
                "by the Critic Agent against retrieved evidence."
            )

else:

    st.info(
        "Please upload and process a PDF before asking questions."
    )


# =====================================
# 7. FOOTER
# =====================================

st.divider()

st.caption(
    "Built with Python, LangGraph, RAG, PostgreSQL, "
    "pgvector, Sentence Transformers and Gemini."
)
