
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors

from rag.retriever import search_documents


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")


client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"


# -----------------------------------
# Helper: Gemini API with Retry
# -----------------------------------

def create_gemini_response(prompt):

    max_retries = 4

    for attempt in range(max_retries):

        try:
            return client.interactions.create(
                model=MODEL,
                input=prompt
            )

        except errors.APIError as error:

            if error.code not in [429, 500, 502, 503, 504]:
                raise

            if attempt == max_retries - 1:
                print("[Gemini] All retry attempts failed.")
                raise

            wait_time = 2 ** (attempt + 1)

            print(
                f"[Gemini] API error {error.code}. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)


# -----------------------------------
# Generate Answer from Retrieved Context
# -----------------------------------

def generate_answer_from_context(
    question,
    results,
    previous_answer=None,
    feedback=None
):

    if not results:
        return "No relevant information was found."

    context_parts = []

    for result in results:

        context_parts.append(
            f"""
SOURCE CHUNK {result.chunk_id}
Document: {result.document_title}
Page: {result.page_number}
Similarity: {float(result.similarity):.4f}

{result.chunk_text}
"""
        )

    context = "\n".join(context_parts)

    # First-time answer generation
    if previous_answer is None:

        task_instruction = """
Generate a clear and concise answer to the question.
Use ONLY the provided evidence.
Do not invent facts.
If evidence is insufficient, clearly state that.
"""

    # Revising an existing answer
    else:

        task_instruction = f"""
Revise the previous answer using the Critic's feedback.

PREVIOUS ANSWER:
{previous_answer}

CRITIC FEEDBACK:
{feedback}

Revision rules:
1. Preserve claims that are supported by the evidence.
2. Correct claims that contradict the evidence.
3. Remove or qualify unsupported claims.
4. If evidence is insufficient, explicitly acknowledge it.
5. Do not invent facts or citations.
6. Write the complete revised answer, not just the corrections.
"""

    prompt = f"""
You are an evidence-grounded research writer.

QUESTION:
{question}

AVAILABLE EVIDENCE:
--------------------
{context}
--------------------

{task_instruction}
"""

    response = create_gemini_response(prompt)

    return response.output_text


# -----------------------------------
# Original RAG Entry Point
# -----------------------------------

def generate_answer(question, top_k=3):

    results = search_documents(
        question,
        top_k=top_k
    )

    if not results:
        return "No relevant information was found."

    answer = generate_answer_from_context(
        question,
        results
    )

    return answer, results


# -----------------------------------
# Testing
# -----------------------------------

if __name__ == "__main__":

    question = "What is the capital of France?"

    output = generate_answer(question)

    if isinstance(output, tuple):
        answer, results = output
    else:
        answer, results = output, []

    print("\n===== RAG ANSWER =====")
    print(answer)

    print("\n===== RETRIEVED EVIDENCE =====")

    for result in results:

        print(f"\nChunk ID: {result.chunk_id}")
        print(f"Similarity: {float(result.similarity):.4f}")
        print(f"Text: {result.chunk_text}")
