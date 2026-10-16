import os

from dotenv import load_dotenv
from google import genai

from rag.retriever import search_documents


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)


def generate_answer(question, top_k=3):

    # --------------------------------
    # STEP 1: Retrieve relevant chunks
    # --------------------------------

    results = search_documents(
        question,
        top_k=top_k
    )

    if not results:
        return "No relevant information was found."

    # --------------------------------
    # STEP 2: Build context
    # --------------------------------

    context_parts = []

    for result in results:

        context_parts.append(
            f"""
SOURCE CHUNK {result.id}
Similarity: {float(result.similarity):.4f}

{result.chunk_text}
"""
        )

    context = "\n".join(context_parts)

    # --------------------------------
    # STEP 3: Create RAG prompt
    # --------------------------------

    prompt = f"""
You are a research assistant.

Answer the user's question using ONLY the
information provided in the context below.

If the context does not contain enough information,
say that the available evidence is insufficient.

Do not invent facts.

Context:
--------------------
{context}
--------------------

Question:
{question}

Provide a clear and concise answer.
"""

    # --------------------------------
    # STEP 4: Ask Gemini
    # --------------------------------

    response = client.interactions.create(
        model="gemini-3.8-flash",
        input=prompt
    )

    return response.output_text, results


if __name__ == "__main__":

    question = "What is the capital of France?"

    answer, results = generate_answer(question)

    print("\n==============================")
    print("        RAG ANSWER")
    print("==============================")

    print("\nQuestion:")
    print(question)

    print("\nAnswer:")
    print(answer)

    print("\n==============================")
    print("     RETRIEVED EVIDENCE")
    print("==============================")

    for result in results:
        print(f"\nChunk ID: {result.id}")
        print(f"Similarity: {float(result.similarity):.4f}")
        print(f"Text: {result.chunk_text}")