"""
Hybrid retriever: combines dense vector search (ChromaDB) + BM25 keyword search
with Reciprocal Rank Fusion (RRF) for re-ranking.
Designed for financial documents where exact term matching (ticker symbols,
regulation names, figures) matters as much as semantic similarity.
"""

import pickle
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document

CHROMA_DIR = "chroma_db"
BM25_INDEX_PATH = "bm25_index.pkl"
TOP_K = 5
RRF_K = 60  # standard RRF constant


def load_retrievers():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    with open(BM25_INDEX_PATH, "rb") as f:
        bm25_data = pickle.load(f)
    return vectorstore, bm25_data["bm25"], bm25_data["chunks"]


def reciprocal_rank_fusion(
    dense_docs: list[Document],
    bm25_docs: list[Document],
    k: int = RRF_K,
) -> list[Document]:
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for rank, doc in enumerate(dense_docs):
        key = doc.page_content[:100]
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
        doc_map[key] = doc

    for rank, doc in enumerate(bm25_docs):
        key = doc.page_content[:100]
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
        doc_map[key] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_map[key] for key, _ in ranked[:TOP_K]]


def hybrid_retrieve(query: str) -> list[Document]:
    vectorstore, bm25, chunks = load_retrievers()

    # Dense retrieval
    dense_results = vectorstore.similarity_search(query, k=TOP_K * 2)

    # BM25 retrieval
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    top_bm25_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:TOP_K * 2]
    bm25_results = [chunks[i] for i in top_bm25_idx]

    # Fuse with RRF
    fused = reciprocal_rank_fusion(dense_results, bm25_results)
    return fused
