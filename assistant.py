"""
Financial RAG assistant: grounded answers with source citations.
Uses hybrid retrieval and enforces faithfulness — will not answer
beyond what the retrieved context supports (critical for regulated environments).
"""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from retriever import hybrid_retrieve

load_dotenv()

SYSTEM_PROMPT = """You are a financial analyst assistant for a banking institution.
Answer questions using ONLY the provided context from official financial documents.

Rules:
- Never fabricate figures, dates, or regulatory references
- If the context is insufficient, say: "The available documents do not contain enough information to answer this question."
- Always cite the source document and page number for each claim
- Flag any forward-looking statements as such

Context:
{context}
"""

HUMAN_PROMPT = "Question: {question}"

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", HUMAN_PROMPT),
])

llm = ChatOpenAI(model="gpt-4o", temperature=0)
chain = prompt | llm | StrOutputParser()


def answer(question: str) -> dict:
    docs = hybrid_retrieve(question)
    context_parts = []
    for doc in docs:
        source = doc.metadata.get("document_name", "unknown")
        page = doc.metadata.get("page", "?")
        context_parts.append(f"[Source: {source}, p.{page}]\n{doc.page_content}")
    context = "\n\n---\n\n".join(context_parts)

    response = chain.invoke({"context": context, "question": question})
    sources = list({
        f"{doc.metadata.get('document_name', 'unknown')} (p.{doc.metadata.get('page', '?')})"
        for doc in docs
    })
    return {"answer": response, "sources": sources, "chunks_used": len(docs)}


def cli():
    print("Financial RAG Assistant — type 'quit' to exit\n")
    while True:
        q = input("Question: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        result = answer(q)
        print(f"\nAnswer: {result['answer']}")
        print(f"Sources: {', '.join(result['sources'])}\n")


if __name__ == "__main__":
    cli()
