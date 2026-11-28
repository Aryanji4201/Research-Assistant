import hashlib
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session

from database.connection import engine
from database.schema import Document, DocumentChunk
from rag.chunker import chunk_pdf


# Load embedding model once
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def calculate_file_hash(pdf_path):
    """Generate SHA-256 hash of the PDF."""
    sha256 = hashlib.sha256()

    with open(pdf_path, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


def ingest_pdf(pdf_path, title=None, source=None):

    pdf_path = Path(pdf_path)

    # 1. Validate PDF
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if title is None:
        title = pdf_path.stem

    if source is None:
        source = str(pdf_path)

    print("\n==============================")
    print("       PDF INGESTION")
    print("==============================")

    print("PDF:", pdf_path)
    print("Title:", title)

    # 2. Calculate file hash
    file_hash = calculate_file_hash(pdf_path)

    print("\nFile Hash:", file_hash)

    # 3. Check for duplicate
    with Session(engine) as session:

        existing_document = (
            session.query(Document)
            .filter(Document.file_hash == file_hash)
            .first()
        )

        if existing_document:
            print("\nDuplicate PDF detected!")
            print("Already exists in Document Library.")
            print("Existing Document ID:", existing_document.id)
            print("Title:", existing_document.title)

            return existing_document.id

    # 4. Extract and chunk PDF
    chunks = chunk_pdf(str(pdf_path))

    if not chunks:
        raise ValueError(
            "No readable text found in the PDF."
        )

    print(f"\nCreated {len(chunks)} chunks.")

    # 5. Extract chunk text
    chunk_texts = [
        chunk["text"]
        for chunk in chunks
    ]

    # 6. Generate embeddings
    print("\nGenerating embeddings...")

    embeddings = embedding_model.encode(
        chunk_texts,
        show_progress_bar=True
    )

    print(
        f"Generated embeddings with shape: {embeddings.shape}"
    )

    # 7. Store document and chunks
    with Session(engine) as session:

        # Recheck before insertion to reduce duplicate race conditions
        existing_document = (
            session.query(Document)
            .filter(Document.file_hash == file_hash)
            .first()
        )

        if existing_document:
            print("\nDuplicate PDF detected!")
            return existing_document.id

        document = Document(
            title=title,
            source=source,
            document_type="pdf",
            file_hash=file_hash
        )

        session.add(document)
        session.flush()

        document_id = document.id

        print("\nDocument ID:", document_id)

        # 8. Store chunks and embeddings
        for i, (chunk, embedding) in enumerate(
            zip(chunks, embeddings)
        ):

            db_chunk = DocumentChunk(
                document_id=document_id,
                chunk_text=chunk["text"],
                embedding=embedding.tolist(),
                page_number=chunk["page_number"],
                metadata_json=None
            )

            session.add(db_chunk)

            print(
                f"Stored chunk {i + 1}/{len(chunks)} "
                f"(Page {chunk['page_number']})"
            )

        # 9. Commit transaction
        session.commit()

    print("\n==============================")
    print("   PDF INGESTION SUCCESSFUL")
    print("==============================")

    print("Document ID:", document_id)
    print("Total chunks:", len(chunks))
    print("Embedding dimensions: 384")

    return document_id


if __name__ == "__main__":

    document_id = ingest_pdf(
        pdf_path="data/raw/research.pdf",
        title="Sample Research Document",
        source="Local PDF"
    )

    print("\nReturned Document ID:", document_id)
