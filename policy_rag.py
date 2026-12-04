"""policy_rag.py -- Shared policy chunking, ChromaDB indexing, and retrieval helpers.

Used by both Part D Task 4 (RAG evaluation) and Part D Task 5 (copilot.py).
"""
import glob
import os
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

POLICY_DIR = os.path.join("data", "policies")


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character chunks without trailing redundant chunks."""
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def get_embedding_function():
    """Return Chroma's built-in ONNXMiniLM_L6_V2 embedding function (no PyTorch required)."""
    return embedding_functions.ONNXMiniLM_L6_V2()


def build_policy_collection(
    size: int = 400,
    overlap: int = 60,
    collection_name: str = "tataplay_policies",
) -> tuple[Any, dict[str, int]]:
    """Load policy files, chunk them, and index them in an in-memory cosine Chroma collection."""
    client = chromadb.Client()
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)

    ef = get_embedding_function()
    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    ids, docs, metas = [], [], []
    chunk_counts: dict[str, int] = {}

    for path in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        chunks = chunk_text(text, size=size, overlap=overlap)
        chunk_counts[fname] = len(chunks)
        for idx, chunk in enumerate(chunks):
            ids.append(f"{fname}__chunk_{idx}")
            docs.append(chunk)
            metas.append({"source": fname, "chunk": idx})

    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection, chunk_counts


def retrieve_from_collection(collection: Any, query: str, k: int = 3) -> list[dict[str, Any]]:
    """Query the Chroma collection and return top-k hits with source, similarity, and text."""
    res = collection.query(query_texts=[query], n_results=k)
    hits = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({
            "source": meta["source"],
            "similarity": float(1.0 - dist),
            "text": doc,
        })
    return hits
