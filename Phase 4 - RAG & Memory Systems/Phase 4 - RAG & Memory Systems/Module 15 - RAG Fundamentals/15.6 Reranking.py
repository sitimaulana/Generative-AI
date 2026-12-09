import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 -> rerank -> return top-3.
    """
    if not chunks:
        return []

    # Format candidates for scoring
    candidate_texts = "\n\n".join(
        f"[Candidate {i+1}]\n{chunk.text}"
        for i, chunk in enumerate(chunks)
    )

    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON array of integers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: [score1, score2, ...]"""

    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",  # cheap model fine for scoring
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )

    import json
    try:
        raw = json.loads(response.choices[0].message.content)
        # Handle both {"scores": [...]} and [...] formats
        scores = raw if isinstance(raw, list) else list(raw.values())[0]
        scores = [float(s) for s in scores]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        # Fall back to original order if parsing fails
        return chunks[:top_k]

    # Apply LLM scores and sort
    scored = [
        (chunk, llm_score)
        for chunk, llm_score in zip(chunks, scores)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top_k chunks with updated scores
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0  # normalise to [0, 1]
        reranked.append(chunk)
    return reranked

# Retrieval pipeline with reranking
def retrieve_and_rerank(
    query: str,
    retriever: "RAGRetriever",
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)