# 18.5 Performance Patterns
# Run with: streamlit run "18.5 Performance Patterns.py"
import hashlib
import json
import math
import time
import uuid
from pathlib import Path

import chromadb
import streamlit as st

st.set_page_config(
    page_title="Performance Patterns", page_icon=":material/bolt:", layout="centered"
)
st.title("Streamlit performance patterns")


# @st.cache_resource: for objects that are NOT serialisable
# (API clients, DB connections, loaded models)
# Created once per server process, shared across all sessions
@st.cache_resource
def get_vector_store(persist_dir: str = "data/chroma_perf"):
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})


# @st.cache_data: for serialisable data (DataFrames, dicts, lists)
# Cached per unique set of arguments, per session
@st.cache_data(ttl=3600, max_entries=50)  # expire after 1 hour
def load_benchmark_results(filepath: str) -> list[dict]:
    path = Path(filepath)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        sample_data = [
            {"model": "nvidia/nemotron-3.5-lightning:free", "latency_ms": 410, "score": 0.89},
            {"model": "gpt-4o-mini", "latency_ms": 360, "score": 0.91},
            {"model": "claude-sonnet-4-5", "latency_ms": 520, "score": 0.95},
        ]
        path.write_text(json.dumps(sample_data, indent=2), encoding="utf-8")
    time.sleep(0.8)  # simulate slow I/O on cache miss
    return json.loads(path.read_text(encoding="utf-8"))


def _mock_embed(text: str, dims: int = 8) -> list[float]:
    """Deterministic normalised vector so ChromaDB add() needs no external API."""
    vals = []
    for idx in range(dims):
        digest = hashlib.sha256(f"{idx}:{text}".encode()).digest()
        vals.append((int.from_bytes(digest[:4], "big") / 2**32) * 2 - 1)
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return [v / norm for v in vals]


# Progress indicators + real ChromaDB store.add()
def index_with_progress(store, texts: list[str], filenames: list[str]) -> None:
    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()
    batch_id = uuid.uuid4().hex[:8]
    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name} ({len(text)} chars)...")
        time.sleep(0.15)
        store.add(
            ids=[f"{batch_id}_{i}"],
            documents=[text],
            embeddings=[_mock_embed(text)],
            metadatas=[{"filename": name, "batch": batch_id}],
        )
        progress.progress(
            (i + 1) / len(texts), text=f"Indexed {i + 1}/{len(texts)}"
        )
    progress.empty()
    status.empty()
    st.success(f"Indexed {len(texts)} documents into ChromaDB.")


store = get_vector_store()

with st.container(border=True):
    st.subheader("1. @st.cache_resource + store.add() progress")
    count_slot = st.empty()
    count_slot.caption(f"Vector store ready. Current chunks: **{store.count()}**")

    with st.container(horizontal=True):
        run_index = st.button("Run progress demo", type="primary")
        reset_store = st.button("Reset vector store")

    if reset_store:
        existing_ids = store.get(include=[])["ids"]
        if existing_ids:
            store.delete(ids=existing_ids)
        count_slot.caption(f"Vector store ready. Current chunks: **{store.count()}**")
        st.info("Vector store cleared.")

    if run_index:
        sample_texts = [
            "Chunk A: Streamlit caches non-serializable clients with cache_resource.",
            "Chunk B: Serializable outputs use cache_data with a TTL.",
            "Chunk C: Progress bars keep long indexing runs responsive.",
        ]
        sample_files = ["doc_a.txt", "doc_b.txt", "doc_c.txt"]
        index_with_progress(store, sample_texts, sample_files)
        count_slot.caption(f"Vector store ready. Current chunks: **{store.count()}**")

with st.container(border=True):
    st.subheader("2. @st.cache_data(ttl=3600) demo")
    st.caption(
        "First click simulates a 0.8s file load; subsequent clicks return instantly from cache."
    )
    with st.container(horizontal=True):
        load_bench = st.button("Load benchmark data")
        clear_cache = st.button("Clear @st.cache_data")

    if clear_cache:
        load_benchmark_results.clear()
        st.info("Cleared @st.cache_data cache. Next load will recompute.")

    if load_bench:
        started = time.perf_counter()
        rows = load_benchmark_results("data/perf_benchmark.json")
        elapsed_ms = (time.perf_counter() - started) * 1000
        source = "cache hit" if elapsed_ms < 100 else "cache miss (disk/IO)"
        st.metric("Load time", f"{elapsed_ms:.1f} ms", delta=source)
        st.dataframe(rows, hide_index=True)
