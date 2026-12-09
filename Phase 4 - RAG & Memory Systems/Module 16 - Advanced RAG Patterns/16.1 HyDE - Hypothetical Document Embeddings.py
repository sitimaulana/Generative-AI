import os
from dataclasses import dataclass

from openai import OpenAI
import numpy as np
from dotenv import load_dotenv

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

# Konsisten dengan pola OpenRouter di Phase 2 dan Phase 3.
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


def embed_texts(
    texts: list[str],
    model: str | None = None,
) -> list[list[float]]:
    """Embed texts with the same OpenRouter client used by Module 16."""
    response = openrouter_client.embeddings.create(
        model=model or os.environ.get("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        input=texts,
    )
    return [
        item.embedding
        for item in sorted(response.data, key=lambda result: result.index)
    ]


def generate_hypothetical_document(
    query: str,
    model: str | None = None,
) -> str:
    """
    Ask the LLM via OpenRouter to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content.""",
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    if not response.choices:
        raise RuntimeError("OpenRouter returned no choices while generating the HyDE hypothesis.")

    choice = response.choices[0]
    content = choice.message.content
    if content is None or not content.strip():
        raise RuntimeError(
            "OpenRouter returned no text while generating the HyDE hypothesis "
            f"(model={response.model!r}, finish_reason={choice.finish_reason!r}). "
            "Check the model/provider or set OPENROUTER_CHAT_MODEL to another supported chat model."
        )
    return content


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


def hyde_retrieve(
    query: str,
    retriever: "RAGRetriever",
    k: int = 5,
    use_both: bool = True,
) -> list["RetrievedChunk"]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    # Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:100]}...")

    # Embed hypothesis for retrieval
    h_embedding = embed_texts([hypothesis])[0]
    q_embedding = embed_texts([query])[0]

    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding],
        n_results=k,
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4),
                metadata=meta,
            ))

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding],
            n_results=k,
            include=["documents", "distances", "metadatas"],
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4),
                    metadata=meta,
                ))

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


if __name__ == "__main__":
    import chromadb

    client = chromadb.Client()
    collection = client.get_or_create_collection(
        name="hyde_demo",
        metadata={"hnsw:space": "cosine"},
    )
    docs = [
        "HyDE generates a hypothetical answer document first, embeds it, and uses that embedding to retrieve similar real documents.",
        "BM25 is a sparse keyword-based retrieval algorithm based on term frequency and inverse document frequency.",
        "ChromaDB is an open-source vector database for storing and querying embeddings.",
    ]
    collection.add(
        ids=["doc_0", "doc_1", "doc_2"],
        documents=docs,
        embeddings=embed_texts(docs),
        metadatas=[{"doc_id": f"doc_{i}", "chunk_index": 0} for i in range(len(docs))],
    )

    class _SimpleRetriever:
        def __init__(self, col):
            self._collection = col

    results = hyde_retrieve("How does HyDE improve retrieval?", _SimpleRetriever(collection), k=2)
    for rank, chunk in enumerate(results, start=1):
        print(f"#{rank} (score={chunk.score:.4f}, {chunk.doc_id}): {chunk.text}")