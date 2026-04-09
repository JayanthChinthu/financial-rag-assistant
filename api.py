"""
FastAPI service for the Financial RAG Assistant.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from assistant import answer

app = FastAPI(
    title="Financial RAG Assistant API",
    description="Grounded Q&A over financial documents with source citations.",
    version="1.0.0",
)


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_used: int


@app.post("/ask", response_model=AnswerResponse)
async def ask(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        result = answer(request.question)
        return AnswerResponse(**result)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Vector index not found. Run ingest.py first.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok"}
