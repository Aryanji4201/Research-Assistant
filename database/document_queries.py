
from sqlalchemy.orm import Session

from database.connection import engine
from database.schema import Document, DocumentChunk


def get_all_documents():

    with Session(engine) as session:

        documents = (
            session.query(Document)
            .order_by(Document.created_at.desc())
            .all()
        )

        return [
            {
                "id": doc.id,
                "title": doc.title,
                "source": doc.source,
                "document_type": doc.document_type,
                "created_at": doc.created_at
            }
            for doc in documents
        ]


def delete_document(document_id):

    with Session(engine) as session:

        document = (
            session.query(Document)
            .filter(Document.id == document_id)
            .first()
        )

        if document is None:
            return False

        session.delete(document)
        session.commit()

        return True


def get_document_details(document_id):

    with Session(engine) as session:

        document = (
            session.query(Document)
            .filter(Document.id == document_id)
            .first()
        )

        if document is None:
            return None

        chunk_count = (
            session.query(DocumentChunk)
            .filter(
                DocumentChunk.document_id == document_id
            )
            .count()
        )

        page_count = (
            session.query(DocumentChunk.page_number)
            .filter(
                DocumentChunk.document_id == document_id
            )
            .distinct()
            .count()
        )

        return {
            "id": document.id,
            "title": document.title,
            "source": document.source,
            "document_type": document.document_type,
            "created_at": document.created_at,
            "total_chunks": chunk_count,
            "total_pages": page_count
        }


if __name__ == "__main__":

    documents = get_all_documents()

    print("\n========== DOCUMENT LIBRARY ==========")

    for doc in documents:

        print(
            f"ID: {doc['id']} | "
            f"Title: {doc['title']} | "
            f"Type: {doc['document_type']}"
        )
