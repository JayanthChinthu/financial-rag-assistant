"""
Ingestion pipeline for financial documents (annual reports, regulatory filings).
Supports hybrid retrieval: dense vector search + BM25 keyword search.
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import pickle

load_dotenv()

DOCS_DIR = "docs"
CHROMA_DIR = "chroma_db"
BM25_INDEX_PATH = "bm25_index.pkl"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def load_financial_documents(docs_dir: str):
    loader = DirectoryLoader(docs_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()
    # Tag each document with source metadata for citation
    for doc in docs:
        filename = os.path.basename(doc.metadata.get("source", "unknown"))
        doc.metadata["document_name"] = filename
        doc.metadata["document_type"] = classify_document(filename)
    print(f"Loaded {len(docs)} pages from {docs_dir}")
    return docs


def classify_document(filename: str) -> str:
    name = filename.lower()
    if "annual" in name or "jaarverslag" in name:
        return "annual_report"
    if "risk" in name or "risico" in name:
        return "risk_report"
    if "regulation" in name or "compliance" in name:
        return "regulatory"
    return "financial_document"


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def build_dense_index(chunks):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"Dense index saved to '{CHROMA_DIR}'")
    return vectorstore


def build_bm25_index(chunks):
    from rank_bm25 import BM25Okapi
    tokenized = [chunk.page_content.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)
    print(f"BM25 index saved to '{BM25_INDEX_PATH}'")


if __name__ == "__main__":
    os.makedirs(DOCS_DIR, exist_ok=True)
    docs = load_financial_documents(DOCS_DIR)
    if not docs:
        print(f"No PDFs found in '{DOCS_DIR}'. Add financial documents and re-run.")
    else:
        chunks = split_documents(docs)
        build_dense_index(chunks)
        build_bm25_index(chunks)
        print("Ingestion complete. Both dense and BM25 indexes ready.")
