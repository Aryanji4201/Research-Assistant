from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from database.connection import engine


embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def search_documents(
    query,
    top_k=5,
    similarity_threshold=0.30,
    document_id=2,
    page_number=None
):

    query_embedding = embedding_model.encode(query)
    query_vector = query_embedding.tolist()

    sql = text("""
        SELECT
            dc.id AS chunk_id,
            dc.document_id,
            d.title AS document_title,
            dc.chunk_text,
            dc.page_number,

            1 - (
                dc.embedding <=> CAST(:query_vector AS vector)
            ) AS similarity

        FROM document_chunks dc

        JOIN documents d
            ON dc.document_id = d.id

        WHERE
            1 - (
                dc.embedding <=> CAST(:query_vector AS vector)
            ) >= :similarity_threshold

            AND (
                CAST(:document_id AS INTEGER) IS NULL
                OR dc.document_id = CAST(:document_id AS INTEGER)
            )
            
            AND (
                CAST(:page_number AS INTEGER) IS NULL
                OR dc.page_number = CAST(:page_number AS INTEGER)
            )

        ORDER BY dc.embedding <=> CAST(:query_vector AS vector)

        LIMIT :top_k
    """)

    with engine.connect() as connection:

        results = connection.execute(
            sql,
            {
                "query_vector": str(query_vector),
                "top_k": top_k,
                "similarity_threshold": similarity_threshold,
                "document_id": document_id,
                "page_number": page_number
            }
        )

        return results.fetchall()


if __name__ == "__main__":

    query = 'what is a sentence transformer?'

    results = search_documents(
        query=query,
        top_k=5,
        similarity_threshold=0.30,
        document_id=2,
        page_number=None
    )

    print("\n===== METADATA-AWARE SEMANTIC SEARCH =====")
    print("Query:", query)

    for result in results:

        print("\nChunk ID:", result.chunk_id)
        print("Document ID:", result.document_id)
        print("Document:", result.document_title)
        print("Page:", result.page_number)
        print("Similarity:", round(float(result.similarity), 4))
        print("Text:", result.chunk_text)