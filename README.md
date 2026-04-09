# Financial RAG Assistant

A grounded Q&A system for financial documents (annual reports, risk reports, regulatory filings) built for regulated banking environments where hallucination is not acceptable.

## Architecture

```
PDFs (Annual Reports, Risk Reports, Regulatory Filings)
         │
    PyPDF Loader → RecursiveCharacterTextSplitter
         │                    │
   Dense Index          BM25 Index
  (ChromaDB +          (Okapi BM25,
text-embedding-3)     keyword-exact match)
         │                    │
         └────── Reciprocal Rank Fusion (RRF) ──────┐
                                                     │
                              Top-K Chunks + Source Citations
                                                     │
                                   GPT-4o (temperature=0)
                                                     │
                          Grounded Answer + Source References
```

## Why Hybrid Retrieval?

Financial documents contain exact figures, ticker symbols, regulation names (e.g. "CRR Article 92", "Basel III Tier 1"), and date-specific data where **keyword precision** (BM25) matters as much as semantic similarity. Pure vector search misses exact-match terms; pure BM25 misses paraphrased queries. RRF fuses both rankings without requiring score normalisation.

## Features

- Hybrid BM25 + dense vector retrieval with Reciprocal Rank Fusion
- Strict grounding: refuses to answer beyond retrieved context
- Automatic document classification (annual report / risk report / regulatory)
- Source citation with document name and page number on every answer
- FastAPI REST interface

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add OPENAI_API_KEY
```

## Usage

**1. Add documents and ingest**
```bash
mkdir docs && cp *.pdf docs/
python ingest.py
```

**2. CLI**
```bash
python assistant.py
```

**3. API**
```bash
uvicorn api:app --reload
# POST http://localhost:8000/ask
# {"question": "What was Rabobank's CET1 ratio in 2023?"}
```

## Stack

- **LangChain** + **ChromaDB** — dense retrieval
- **rank-bm25** — BM25 keyword retrieval
- **Reciprocal Rank Fusion** — rank fusion without score normalisation
- **GPT-4o** (temperature=0) — zero-temperature for factual consistency
- **FastAPI** — REST interface
- **RAGAS** — evaluation suite (context recall, faithfulness, answer relevance)
