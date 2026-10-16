from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session

from database.connection import engine
from database.schema import Document, DocumentChunk
from rag.chunker import chunk_pdf


# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


PDF_PATH = "data/raw/research.pdf"


def main():

    # 1. Extract and chunk the PDF
    chunks = chunk_pdf(PDF_PATH)

    print(f"Created {len(chunks)} chunks")

    # 2. Create document record
    document = Document(
        title="A Survey of Transformers",
        source="AI Open - Research Paper",
        document_type="pdf"
    )

    with Session(engine) as session:

        session.add(document)

        # Generate the document ID
        session.flush()

        print(f"Document ID: {document.id}")

        # 3. Extract chunk text
        chunk_texts = [
            chunk["text"]
            for chunk in chunks
        ]

        # 4. Generate embeddings
        print("Generating embeddings...")

        embeddings = embedding_model.encode(
            chunk_texts,
            show_progress_bar=True
        )

        print(
            f"Generated embeddings with shape: {embeddings.shape}"
        )

        # 5. Store chunks + embeddings
        for i, (chunk, embedding) in enumerate(
            zip(chunks, embeddings)
        ):

            db_chunk = DocumentChunk(
                document_id=document.id,
                chunk_text=chunk["text"],
                embedding=embedding.tolist(),
                page_number=chunk["page_number"],
                metadata_json=None
            )

            session.add(db_chunk)

            print(
                f"Stored chunk {i + 1}/"
                f"{len(chunks)} "
                f"(page {chunk['page_number']})"
            )

        # 6. Commit everything
        session.commit()

        print("\n==============================")
        print("PDF INGESTION SUCCESSFUL")
        print("==============================")
        print(f"Document ID: {document.id}")
        print(f"Total chunks: {len(chunks)}")
        print("Embeddings: 384-dimensional")
        print("Stored in PostgreSQL + pgvector")


if __name__ == "__main__":
    main()