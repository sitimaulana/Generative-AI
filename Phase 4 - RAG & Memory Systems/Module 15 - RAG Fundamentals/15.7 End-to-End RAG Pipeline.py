import importlib.util
import os
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")
openai_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)


def _load_module(filename: str):
    path = Path(__file__).parent / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import chromadb

_mod_15_3 = _load_module("15.3 Embedding and Indexing Pipeline.py")
_mod_15_4 = _load_module("15.4 The Retrieval Pipeline.py")
_mod_15_5 = _load_module("15.5 Context Injection and Prompt Construction.py")
_mod_15_6 = _load_module("15.6 Reranking.py")

Chunk = _mod_15_3.Chunk
RAGRetriever = _mod_15_4.RAGRetriever
RAGPromptBuilder = _mod_15_5.RAGPromptBuilder
retrieve_and_rerank = _mod_15_6.retrieve_and_rerank


def _embed_texts(texts: list[str]) -> list[list[float]]:
    resp = openai_client.embeddings.create(
        model="nvidia/nemotron-3.5-embed-1b:free",
        input=texts,
    )
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


_mod_15_4.embed_texts = _embed_texts


class RAGIndexer:
    """Builds and manages a ChromaDB collection for RAG retrieval."""
    def __init__(self, collection_name: str, persist_dir: str = "/tmp/rag_index"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: list[Chunk], extra_metadata: dict | None = None) -> None:
        new_chunks = []
        for chunk in chunks:
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            existing = self._collection.get(ids=[chunk_id])
            if not existing["ids"]:
                new_chunks.append((chunk_id, chunk))
        if not new_chunks:
            print("All chunks already indexed.")
            return
        texts = [c.text for _, c in new_chunks]
        resp = openai_client.embeddings.create(
            model="nvidia/nemotron-3.5-embed-1b:free",
            input=texts,
        )
        embeddings = [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]
        self._collection.add(
            ids=[cid for cid, _ in new_chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "chunk_index": c.chunk_index,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    **(extra_metadata or {}),
                }
                for _, c in new_chunks
            ],
        )
        print(f"Indexed {len(new_chunks)} new chunks. Total: {self._collection.count()}")


def fixed_char_chunk(text: str, doc_id: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(Chunk(doc_id=doc_id, chunk_index=idx, text=text[start:end], char_start=start, char_end=end))
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
        idx += 1
    return chunks


def sentence_chunk(text: str, doc_id: str, max_chars: int = 500) -> list[Chunk]:
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    chunks, buf, start, idx = [], "", 0, 0
    for s in sentences:
        candidate = f"{buf}. {s}".strip(". ") if buf else s
        if len(candidate) > max_chars and buf:
            chunks.append(Chunk(doc_id=doc_id, chunk_index=idx, text=buf + ".", char_start=start, char_end=start + len(buf) + 1))
            start += len(buf) + 1
            buf = s
            idx += 1
        else:
            buf = candidate
    if buf:
        chunks.append(Chunk(doc_id=doc_id, chunk_index=idx, text=buf + ".", char_start=start, char_end=start + len(buf) + 1))
    return chunks


def recursive_split(text: str, doc_id: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    return fixed_char_chunk(text, doc_id, chunk_size=chunk_size, overlap=overlap)

class RAGPipeline:
    """
    Complete RAG pipeline: index -> retrieve -> rerank -> generate.
    """
    def __init__(
        self,
        indexer: "RAGIndexer",
        retriever: "RAGRetriever",
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "openai/gpt-4o-mini",
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate
        response = openai_client.chat.completions.create(
            model=model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"doc_id": c.doc_id, "chunk_index": c.chunk_index,
                 "text": c.text, "score": c.score}
                for c in chunks
            ],
            "chunks_used": len(chunks),
        }


if __name__ == "__main__":
    indexer = RAGIndexer(collection_name="demo_rag_15_7")
    retriever = RAGRetriever(collection=indexer._collection)
    pipeline = RAGPipeline(indexer=indexer, retriever=retriever, use_reranking=False, final_k=2)

    docs = [
        "RAG (Retrieval-Augmented Generation) combines vector retrieval with an LLM so answers are grounded in external documents.",
        "Chunking splits long documents into smaller pieces before embedding them into a vector database like ChromaDB.",
    ]
    pipeline.add_documents(docs, doc_ids=["rag_intro", "chunking_intro"])

    result = pipeline.query("How does RAG ground its answers?")
    print("Question:", result["question"])
    print("Answer:", result["answer"])
    print("Chunks used:", result["chunks_used"])
    for src in result["sources"]:
        print(f"- {src['doc_id']}#{src['chunk_index']} (score={src['score']:.3f}): {src['text']}")