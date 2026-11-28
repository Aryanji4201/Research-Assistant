
import json
import re

from rag.rag_pipeline import create_gemini_response


# -----------------------------------
# Helper: Parse Gemini JSON response
# -----------------------------------


def parse_json_response(response_text):

    # Remove optional Markdown code fences
    cleaned = response_text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            count=1,
            flags=re.IGNORECASE
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned,
            count=1
        )

    # Repair invalid backslash escapes inside JSON strings
    repaired = []
    inside_string = False
    i = 0

    while i < len(cleaned):

        char = cleaned[i]

        if char == '"' and (i == 0 or cleaned[i - 1] != "\\"):
            inside_string = not inside_string
            repaired.append(char)
            i += 1
            continue

        if inside_string and char == "\\" and i + 1 < len(cleaned):

            next_char = cleaned[i + 1]

            # Valid JSON escape characters
            if next_char in '"\\/bfnrt':
                repaired.append(char)
                repaired.append(next_char)
                i += 2
                continue

            # Valid Unicode escape
            if next_char == "u" and i + 5 < len(cleaned):
                hex_value = cleaned[i + 2:i + 6]

                if all(c in "0123456789abcdefABCDEF" for c in hex_value):
                    repaired.append(cleaned[i:i + 6])
                    i += 6
                    continue

            # Invalid escape: preserve the backslash literally
            repaired.append("\\\\")
            i += 1
            continue

        # Escape actual newlines inside JSON strings
        if inside_string and char == "\n":
            repaired.append("\\n")
        elif inside_string and char == "\r":
            repaired.append("\\r")
        elif inside_string and char == "\t":
            repaired.append("\\t")
        else:
            repaired.append(char)

        i += 1

    cleaned = "".join(repaired)

    try:
        data = json.loads(cleaned)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Gemini returned invalid JSON: {cleaned}"
        ) from error

    if not isinstance(data, dict):
        raise ValueError("Gemini response must be a JSON object.")

    return data



# -----------------------------------
# 1. Extract factual claims
# -----------------------------------

def extract_claims(answer):

    prompt = f"""
You are a factual claim extraction system.

Extract individual factual claims from the answer below.

Rules:
1. Extract only factual statements.
2. Split compound statements into separate claims where possible.
3. Do not add new information.
4. Do not strengthen or change the meaning of claims.
5. For every claim, provide the original sentence
   from the answer that contains that claim.
6. The original_sentence should be copied word-for-word
   from the answer. Do not paraphrase it.
7. Return an empty list if there are no factual claims.

Answer:
{answer}

Return ONLY valid JSON in this format:

{{
    "claims": [
        {{
            "claim": "Individual factual claim",
            "original_sentence": "Original sentence from the answer"
        }}
    ]
}}
"""

    response = create_gemini_response(prompt)

    data = parse_json_response(response.output_text)

    claims = data.get("claims")

    if not isinstance(claims, list):
        raise ValueError("Claim extraction did not return a list.")

    # Validate extracted claims
    for item in claims:

        if not isinstance(item, dict):
            raise ValueError("Each extracted claim must be a dictionary.")

        if not isinstance(item.get("claim"), str) or not item["claim"].strip():
            raise ValueError("A claim is missing or invalid.")

        if not isinstance(item.get("original_sentence"), str):
            raise ValueError("Original sentence is missing or invalid.")

        if not item["original_sentence"].strip():
            raise ValueError("Original sentence is empty.")

    return claims


# -----------------------------------
# 2. Verify claims against evidence
# -----------------------------------

def verify_claims(claims, evidence):

    if not claims:
        return []

    if not evidence:
        return [
            {
                "claim": item["claim"],
                "original_sentence": item["original_sentence"],
                "verdict": "INSUFFICIENT",
                "evidence_chunk_ids": [],
                "reason": "No evidence was retrieved.",
                "sources": []
            }
            for item in claims
        ]

    # Prepare evidence for verification
    evidence_parts = []

    for item in evidence:

        evidence_parts.append(
            f"""
Chunk ID: {item.chunk_id}
Document: {item.document_title}
Page: {item.page_number}

Evidence:
{item.chunk_text}
"""
        )

    context = "\n".join(evidence_parts)

    prompt = f"""
You are a strict evidence-based fact verification system.

Verify every claim using ONLY the evidence provided below.

Possible verdicts:

SUPPORTED:
The evidence directly supports the claim.

CONTRADICTED:
The evidence directly conflicts with the claim.

INSUFFICIENT:
The evidence does not provide enough information to decide.

Rules:
1. Do not use outside knowledge.
2. Do not assume that an unmentioned claim is false.
3. Do not mark a claim SUPPORTED merely because it sounds correct.
4. Cite only chunk IDs that actually support your reasoning.
5. If evidence is incomplete or ambiguous, use INSUFFICIENT.
6. Return exactly one result for every input claim.
7. Return results in exactly the same order as the input claims.
8. Do not skip, merge, or rewrite any claims.

Evidence:
-------------------------
{context}
-------------------------

Claims:
{json.dumps(claims, ensure_ascii=False)}

Return ONLY valid JSON in this format:

{{
    "results": [
        {{
            "claim": "Individual factual claim",
            "verdict": "SUPPORTED",
            "evidence_chunk_ids": [6],
            "reason": "The evidence explicitly supports this claim."
        }}
    ]
}}
"""

    # Use shared retry-enabled Gemini function
    response = create_gemini_response(prompt)

    data = parse_json_response(response.output_text)

    results = data.get("results")

    if not isinstance(results, list):
        raise ValueError("Verification did not return a results list.")

    # Ensure every claim has exactly one result
    if len(results) != len(claims):
        raise ValueError(
            "Verifier returned a different number of results than input claims."
        )

    # Validate claim order and attach original sentences
    for result, original_claim in zip(results, claims):

        if not isinstance(result, dict):
            raise ValueError("Each verification result must be a dictionary.")

        if result.get("claim") != original_claim["claim"]:
            raise ValueError(
                "Verifier changed the claim or returned results in a different order."
            )

        result["original_sentence"] = original_claim["original_sentence"]

    # Validate model output
    valid_verdicts = {
        "SUPPORTED",
        "CONTRADICTED",
        "INSUFFICIENT"
    }

    valid_chunk_ids = {
        item.chunk_id for item in evidence
    }

    for result in results:

        if result.get("verdict") not in valid_verdicts:
            raise ValueError(
                f"Invalid verdict: {result.get('verdict')}"
            )

        if not isinstance(result.get("evidence_chunk_ids"), list):
            raise ValueError("Evidence chunk IDs must be a list.")

        if not set(result["evidence_chunk_ids"]).issubset(valid_chunk_ids):
            raise ValueError("Verifier returned an unknown evidence chunk ID.")

        if not isinstance(result.get("reason"), str):
            raise ValueError("Verification reason must be a string.")

    # Map chunk IDs to actual source metadata
    evidence_by_id = {
        item.chunk_id: item
        for item in evidence
    }

    # Attach source metadata to every claim
    for result in results:

        source_ids = result["evidence_chunk_ids"]

        result["sources"] = [
            {
                "document_title": evidence_by_id[chunk_id].document_title,
                "page_number": evidence_by_id[chunk_id].page_number,
                "chunk_id": evidence_by_id[chunk_id].chunk_id,
                "similarity": float(evidence_by_id[chunk_id].similarity)
            }
            for chunk_id in source_ids
        ]

    return results


# -----------------------------------
# 3. Complete critic workflow
# -----------------------------------

def critique_answer(answer, evidence):

    print("\n[Critic Agent] Extracting factual claims...")

    claims = extract_claims(answer)

    print(f"[Critic Agent] Extracted {len(claims)} claims.")

    print("\n[Critic Agent] Verifying claims against evidence...")

    verification_results = verify_claims(
        claims=claims,
        evidence=evidence
    )

    print("[Critic Agent] Verification completed.")

    return verification_results
