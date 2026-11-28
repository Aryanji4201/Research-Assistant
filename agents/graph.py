
from typing import TypedDict, Any, Optional

from langgraph.graph import StateGraph, START, END

from rag.retriever import search_documents
from rag.rag_pipeline import generate_answer_from_context
from agents.critic import critique_answer


# 1. Define the shared workflow state
class ResearchState(TypedDict):
    question: str
    document_id: Optional[int]
    top_k: int
    results: list[Any]
    answer: str
    verification: list[dict]
    verification_history: list[list[dict]]
    revision_feedback: str
    revision_count: int
    max_revisions: int
    test_mode: bool


# 2. Retriever Agent
def retrieve_evidence(state: ResearchState):
    print("\n[Retriever Agent] Searching documents...")

    results = search_documents(
        query=state["question"],
        top_k=state["top_k"],
        document_id=state["document_id"]
    )

    print("\n[Retriever Agent] Retrieved Sources:")

    for result in results:
        print(
            f"Document: {result.document_title} | "
            f"Page: {result.page_number} | "
            f"Chunk ID: {result.chunk_id} | "
            f"Similarity: {result.similarity:.4f}"
        )

    if not results:
        raise ValueError(
            f"No relevant evidence found for Document ID "
            f"{state['document_id']}."
        )

    return {"results": results}


# 3. Writer Agent
def writer_node(state: ResearchState):

    # First answer generation
    if not state["answer"]:
        print("\n[Writer Agent] Generating initial answer...")

        answer = generate_answer_from_context(
            question=state["question"],
            results=state["results"]
        )

        # Inject a false claim to test fact-checking
        if state.get("test_mode", False):
            answer += (
                "\n\nThe original Transformer architecture "
                "was developed by NASA in 1995."
            )

        print("[Writer Agent] Initial answer generated.")

        return {"answer": answer}

    # Revise previous answer
    print(
        f"\n[Writer Agent] Revising answer "
        f"(Revision {state['revision_count'] + 1})..."
    )

    answer = generate_answer_from_context(
        question=state["question"],
        results=state["results"],
        previous_answer=state["answer"],
        feedback=state["revision_feedback"]
    )

    print("[Writer Agent] Revised answer generated.")

    return {
        "answer": answer,
        "revision_count": state["revision_count"] + 1
    }


# 4. Critic Agent
def critic_node(state: ResearchState):
    print("\n[Critic Agent] Reviewing generated answer...")

    verification = critique_answer(
        answer=state["answer"],
        evidence=state["results"]
    )

    # Keep history of every verification round
    history = state.get("verification_history", [])
    updated_history = history + [verification]

    # Build feedback for unsupported claims
    feedback_parts = []

    for item in verification:
        verdict = item.get("verdict", "INSUFFICIENT")

        if verdict != "SUPPORTED":
            feedback_parts.append(
                f"""
Claim: {item.get('claim', 'Unknown claim')}
Verdict: {verdict}
Reason: {item.get('reason', 'No reason provided')}
Evidence chunks: {item.get('evidence_chunk_ids', [])}
"""
            )

    revision_feedback = "\n".join(feedback_parts)

    print(
        f"[Critic Agent] Verified {len(verification)} claims."
    )

    return {
        "verification": verification,
        "verification_history": updated_history,
        "revision_feedback": revision_feedback
    }


# 5. Conditional routing
def route_after_critic(state: ResearchState):

    verification = state["verification"]

    if not verification:
        print("\n[Router] No claims found. Finishing workflow.")
        return "finish"

    all_supported = all(
        item.get("verdict") == "SUPPORTED"
        for item in verification
    )

    if all_supported:
        print("\n[Router] All claims supported. Finishing workflow.")
        return "finish"

    if state["revision_count"] < state["max_revisions"]:
        print("\n[Router] Issues found. Sending answer for revision.")
        return "revise"

    print("\n[Router] Maximum revisions reached. Finishing workflow.")
    return "finish"


# 6. Build the LangGraph workflow
workflow = StateGraph(ResearchState)

workflow.add_node("retrieve_evidence", retrieve_evidence)
workflow.add_node("writer", writer_node)
workflow.add_node("critic", critic_node)

workflow.add_edge(START, "retrieve_evidence")
workflow.add_edge("retrieve_evidence", "writer")
workflow.add_edge("writer", "critic")

workflow.add_conditional_edges(
    "critic",
    route_after_critic,
    {
        "revise": "writer",
        "finish": END
    }
)

research_graph = workflow.compile()


# 7. Add inline citations
def add_inline_citations(answer, verification):
    """
    Add inline citations using verified claim metadata.
    """

    citations_by_sentence = {}

    for item in verification:

        if item.get("verdict") != "SUPPORTED":
            continue

        sentence = item.get("original_sentence", "")
        sources = item.get("sources", [])

        if not sentence or not sources:
            continue

        if sentence not in citations_by_sentence:
            citations_by_sentence[sentence] = []

        for source in sources:

            citation = (
                f"{source['document_title']}, "
                f"p. {source['page_number']}"
            )

            if citation not in citations_by_sentence[sentence]:
                citations_by_sentence[sentence].append(citation)

    for sentence, citations in citations_by_sentence.items():

        if sentence in answer and citations:

            citation_text = " [" + "; ".join(citations) + "]"

            answer = answer.replace(
                sentence,
                sentence + citation_text,
                1
            )

    return answer


# 8. Reusable research function
def run_research(
    question: str,
    document_id: int,
    top_k: int = 5,
    max_revisions: int = 2
):
    """
    Run the complete research workflow on a selected PDF.

    Returns the final state containing:
    - Answer
    - Retrieved evidence
    - Fact-check results
    - Verification history
    - Revision count
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    initial_state = {
        "question": question,
        "document_id": document_id,
        "top_k": top_k,
        "results": [],
        "answer": "",
        "verification": [],
        "verification_history": [],
        "revision_feedback": "",
        "revision_count": 0,
        "max_revisions": max_revisions,
        "test_mode": False
    }

    final_state = research_graph.invoke(initial_state)

    # Add citations to the final answer
    final_state["final_answer"] = add_inline_citations(
        final_state["answer"],
        final_state["verification"]
    )

    return final_state


# 9. Print final report
def print_research_report(final_state):

    print("\n================================")
    print("          RESEARCH ANSWER")
    print("================================")

    print(final_state["final_answer"])

    print("\n================================")
    print("          FINAL FACT CHECK")
    print("================================")

    for item in final_state["verification"]:

        print(f"\nClaim: {item.get('claim')}")
        print(f"Verdict: {item.get('verdict')}")
        print(f"Reason: {item.get('reason')}")

        print("Sources:")

        sources = item.get("sources", [])

        if sources:
            for source in sources:
                print(
                    f"  - {source['document_title']} | "
                    f"Page: {source['page_number']} | "
                    f"Chunk ID: {source['chunk_id']} | "
                    f"Similarity: {source['similarity']:.4f}"
                )
        else:
            print("  - No supporting source identified.")

    print("\n================================")
    print("         REVISION SUMMARY")
    print("================================")

    print("Revisions performed:", final_state["revision_count"])
    print(
        "Verification rounds:",
        len(final_state["verification_history"])
    )

    if any(
        item.get("verdict") != "SUPPORTED"
        for item in final_state["verification"]
    ):
        print("Warning: Some claims remain unresolved.")
    else:
        print("All final claims are supported by retrieved evidence.")


# 10. Terminal execution
if __name__ == "__main__":

    question = "What is self-attention in Transformer models?"

    # Select the PDF:
    # 2 = A Survey of Transformers
    # 3 = Sample Research Document
    selected_document_id = 2

    final_state = run_research(
        question=question,
        document_id=selected_document_id
    )

    print_research_report(final_state)
