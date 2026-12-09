from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


def embed_texts(texts: list[str]) -> list[list[float]]:
    # Mock embedding untuk tes lokal (ganti dengan model embedding asli di produksi)
    return [[0.1, 0.2, 0.3] for _ in texts]


class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(similarity, 4),
                    metadata=meta,
                )
            )
        return sorted(chunks, key=lambda c: c.score, reverse=True)


if __name__ == "__main__":
    class MockCollection:
        def count(self) -> int:
            return 2

        def query(self, **kwargs) -> dict:
            return {
                "documents": [
                    [
                        "RAG adalah Retrieval-Augmented Generation.",
                        "Python adalah bahasa pemrograman.",
                    ]
                ],
                "distances": [[0.15, 0.85]],
                "metadatas": [
                    [
                        {"doc_id": "doc_1", "chunk_index": 0},
                        {"doc_id": "doc_2", "chunk_index": 1},
                    ]
                ],
            }

    retriever = RAGRetriever(MockCollection())
    hasil = retriever.retrieve("Apa itu RAG?", k=2)
    for chunk in hasil:
        print(chunk)