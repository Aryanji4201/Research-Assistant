from tools.pdf_loader import extract_text_from_pdf


CHUNK_SIZE = 200
CHUNK_OVERLAP = 80


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()

    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def chunk_pdf(pdf_path):

    pages = extract_text_from_pdf(pdf_path)

    all_chunks = []

    for page in pages:

        page_chunks = chunk_text(page["text"])

        for chunk in page_chunks:

            all_chunks.append({
                "page_number": page["page_number"],
                "text": chunk
            })

    return all_chunks


if __name__ == "__main__":

    pdf_path = "data/raw/research.pdf"

    chunks = chunk_pdf(pdf_path)

    print("==============================")
    print("       CHUNKING RESULT")
    print("==============================")

    print(f"Total chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks[:5]):

        print("\n------------------------------")
        print(f"Chunk {i + 1}")
        print(f"Page: {chunk['page_number']}")
        print("------------------------------")

        print(chunk["text"][:800])