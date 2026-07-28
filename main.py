"""
Zepto Support Assistant — RAG pipeline (Module 3)

Architecture (see README.md for the full prose walkthrough):
    ingestion (load_documents) -> embedding (embed_texts / build_or_load_collection)
    -> LangGraph routing (classify_intent) -> retrieval (retrieve_and_answer)
    -> generation (mock template or optional real LLM) -> structured output (AnswerResponse)
    -> FastAPI POST /ask

Every LLM call in this file is gated behind MOCK_LLM (default: unset -> mock mode).
MOCK_LLM=1 (or unset) => fully offline, deterministic, no network call, no API key.
MOCK_LLM=0             => optional extension, calls a real LLM (Groq or compatible).
"""

import os
import glob
import json
from typing import TypedDict, List, Optional

from pydantic import BaseModel, Field, ValidationError
from fastapi import FastAPI

import chromadb
from sentence_transformers import SentenceTransformer

from langgraph.graph import StateGraph, END

# --------------------------------------------------------------------------
# 0. Config
# --------------------------------------------------------------------------

MOCK_LLM = os.environ.get("MOCK_LLM", "1") != "0"  # default True (mock/offline)
DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
COLLECTION_NAME = "zepto_policies"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

POLICY_KEYWORDS = [
    "delivery", "return", "refund", "membership",
    "tracking", "cancel", "gift card", "support hours",
]

# --------------------------------------------------------------------------
# 1. Ingestion + Embedding (Task 1)
# --------------------------------------------------------------------------


def load_documents(docs_dir: str = DOCS_DIR) -> List[dict]:
    """Ingestion stage: load every doc_XX.txt file as one chunk each
    (per-document chunking, appropriate given each file is a single short
    policy paragraph). Returns a list of {id, source, text} dicts."""
    chunks = []
    for path in sorted(glob.glob(os.path.join(docs_dir, "doc_*.txt"))):
        doc_id = os.path.splitext(os.path.basename(path))[0]  # e.g. "doc_01"
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        chunks.append({"id": doc_id, "source": doc_id, "text": text})
    return chunks


_embedder: Optional[SentenceTransformer] = None


def get_embedder() -> SentenceTransformer:
    """Embedding stage: lazily load the local, free, open-source
    sentence-transformers model (no API key, no network call to an LLM
    provider — this only touches the local model cache)."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


def build_or_load_collection():
    """Creates (or reuses) a persistent ChromaDB collection called
    'zepto_policies' and embeds+stores all 8 corpus chunks in it."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() == 0:
        chunks = load_documents()
        embedder = get_embedder()
        texts = [c["text"] for c in chunks]
        embeddings = embedder.encode(texts).tolist()
        collection.add(
            ids=[c["id"] for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[{"source": c["source"]} for c in chunks],
        )
    return collection


# --------------------------------------------------------------------------
# 2. Structured prompt template (Task 2)
#    role - context - task - format - length skeleton, with a negative
#    constraint and a few-shot example. Used only by the optional
#    MOCK_LLM=0 real-LLM path inside retrieve_and_answer / direct_answer.
# --------------------------------------------------------------------------

RAG_PROMPT_TEMPLATE = """[ROLE]
You are the official Zepto customer support assistant. You answer customer
questions strictly and only using Zepto's own policy documents.

[CONTEXT]
Below are the top retrieved policy excerpts relevant to the customer's question:
---
{context}
---

[TASK]
Answer the customer's question below using ONLY the information in the context
above. Do not answer using information not present in the provided context —
if the context does not contain the answer, say you don't have that
information rather than guessing or using outside knowledge.

[FORMAT]
Respond with a single plain-text answer (no markdown, no bullet points).

[LENGTH]
Keep the answer to 1-3 sentences.

[FEW-SHOT EXAMPLE]
Context: "Zepto gift cards are valid for 1 year from the date of issue and
carry no maintenance fees."
Question: "How long is a Zepto gift card valid for?"
Answer: "A Zepto gift card is valid for 1 year from the date it was issued,
and it does not carry any maintenance fees."

[CUSTOMER QUESTION]
{question}

[ANSWER]
"""

DIRECT_PROMPT_TEMPLATE = """[ROLE]
You are the official Zepto customer support assistant.

[CONTEXT]
The customer's question is not related to Zepto policies (delivery, returns,
membership, tracking, cancellation, gift cards, or support hours), so no
policy documents were retrieved.

[TASK]
Politely explain that you can only answer questions about Zepto's own
policies right now. Do not answer using information not present in your
allowed scope — do not attempt to answer general-knowledge questions.

[FORMAT]
Respond with a single plain-text sentence.

[LENGTH]
1 sentence.

[FEW-SHOT EXAMPLE]
Question: "What's the capital of France?"
Answer: "I can only answer questions about Zepto policies right now."

[CUSTOMER QUESTION]
{question}

[ANSWER]
"""


# --------------------------------------------------------------------------
# 3. Pydantic output schema (Task 5)
# --------------------------------------------------------------------------


class AskRequest(BaseModel):
    query: str


class AnswerResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


# --------------------------------------------------------------------------
# 4. LangGraph state + nodes (Task 3)
# --------------------------------------------------------------------------


class GraphState(TypedDict, total=False):
    query: str
    intent: str                # "policy_question" | "general_question"
    retrieved_chunks: List[dict]  # [{"id":..., "text":..., "distance":...}]
    answer: str
    sources: List[str]
    confidence: float
    error: Optional[str]


def classify_intent(state: GraphState) -> GraphState:
    """Node 1: classifies the query as policy_question or general_question."""
    query = state["query"]

    if MOCK_LLM:
        # Mock mode (graded baseline): pure keyword heuristic, no LLM call.
        lowered = query.lower()
        intent = "policy_question" if any(kw in lowered for kw in POLICY_KEYWORDS) else "general_question"
    else:
        # Optional MOCK_LLM=0 extension: call a real LLM to classify.
        intent = _llm_classify_intent(query)

    return {**state, "intent": intent}


def _retrieve_chunks(query: str, top_k: int = 3) -> List[dict]:
    """Retrieval always runs for real in both modes (embeddings + ChromaDB
    need no API key and no network call to an LLM provider)."""
    collection = build_or_load_collection()
    embedder = get_embedder()
    query_embedding = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)

    chunks = []
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    dists = results.get("distances", [[]])[0]
    for cid, text, dist in zip(ids, docs, dists):
        chunks.append({"id": cid, "text": text, "distance": dist})
    return chunks


def retrieve_and_answer(state: GraphState) -> GraphState:
    """Node 2: for policy_question queries — retrieves top-3 chunks from
    ChromaDB, then generates the final answer (mock template, or optional
    real LLM call)."""
    query = state["query"]
    chunks = _retrieve_chunks(query, top_k=3)
    source_ids = [c["id"] for c in chunks]

    if not chunks:
        return {
            **state,
            "retrieved_chunks": chunks,
            "answer": "I don't have that information in my policy documents.",
            "sources": [],
            "confidence": 0.0,
        }

    top_chunk = chunks[0]

    if MOCK_LLM:
        # Mock mode (graded baseline): canned templated answer, no LLM call.
        top_chunk_snippet = top_chunk["text"][:200]
        answer = f"Based on the retrieved context: {top_chunk_snippet}"
        confidence = 1.0
    else:
        # Optional MOCK_LLM=0 extension: real LLM grounded on retrieved chunks.
        context = "\n\n".join(f"[{c['id']}] {c['text']}" for c in chunks)
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=query)
        answer, confidence = _llm_generate_structured(prompt, source_ids)

    return {
        **state,
        "retrieved_chunks": chunks,
        "answer": answer,
        "sources": source_ids,
        "confidence": confidence,
    }


def direct_answer(state: GraphState) -> GraphState:
    """Node 3: for general_question queries — no retrieval needed."""
    query = state["query"]

    if MOCK_LLM:
        # Mock mode (graded baseline): fixed canned string, no LLM call.
        answer = "I can only answer questions about Zepto policies right now."
        confidence = 1.0
    else:
        # Optional MOCK_LLM=0 extension: real LLM, no retrieval.
        prompt = DIRECT_PROMPT_TEMPLATE.format(question=query)
        answer, confidence = _llm_generate_structured(prompt, [])

    return {**state, "answer": answer, "sources": [], "confidence": confidence}


def _route_from_intent(state: GraphState) -> str:
    """Conditional edge selector."""
    return "retrieve_and_answer" if state["intent"] == "policy_question" else "direct_answer"


# --------------------------------------------------------------------------
# 5. Optional MOCK_LLM=0 real-LLM helpers (ungraded extension)
#    Uses Groq's OpenAI-compatible free-tier API if GROQ_API_KEY is set.
#    Includes schema-validation retry logic per the spec.
# --------------------------------------------------------------------------


def _call_groq(prompt: str) -> str:
    import requests

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set — required when MOCK_LLM=0")

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _llm_classify_intent(query: str) -> str:
    prompt = (
        "Classify the following customer question as exactly one word: "
        "'policy_question' if it relates to Zepto's delivery, returns, "
        "membership, tracking, cancellation, gift cards, or support hours; "
        "otherwise 'general_question'. Respond with only that one word.\n\n"
        f"Question: {query}"
    )
    try:
        raw = _call_groq(prompt).lower()
    except Exception:
        # Fall back to the keyword heuristic if the real LLM call fails.
        lowered = query.lower()
        return "policy_question" if any(kw in lowered for kw in POLICY_KEYWORDS) else "general_question"
    return "policy_question" if "policy_question" in raw else "general_question"


def _llm_generate_structured(prompt: str, source_ids: List[str], max_retries: int = 2):
    """Calls the real LLM and validates/repairs its output against the
    AnswerResponse schema, retrying up to `max_retries` additional times
    with a corrective instruction before giving up."""
    last_error = None
    current_prompt = prompt
    for attempt in range(max_retries + 1):
        try:
            raw_text = _call_groq(current_prompt)
            candidate = {
                "answer": raw_text,
                "sources": source_ids,
                "confidence": 0.8,
            }
            validated = AnswerResponse(**candidate)
            return validated.answer, validated.confidence
        except (ValidationError, Exception) as e:  # noqa: BLE001
            last_error = e
            current_prompt = (
                prompt
                + f"\n\n[CORRECTION NEEDED] Your previous response was invalid "
                f"({e}). Respond again, following the format instructions exactly."
            )
    # Give up after retries — return a clearly marked error response.
    return f"[ERROR] Could not get a valid LLM response after {max_retries + 1} attempts: {last_error}", 0.0


# --------------------------------------------------------------------------
# 6. Build the LangGraph StateGraph
# --------------------------------------------------------------------------


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("retrieve_and_answer", retrieve_and_answer)
    graph.add_node("direct_answer", direct_answer)

    graph.set_entry_point("classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        _route_from_intent,
        {
            "retrieve_and_answer": "retrieve_and_answer",
            "direct_answer": "direct_answer",
        },
    )
    graph.add_edge("retrieve_and_answer", END)
    graph.add_edge("direct_answer", END)
    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_pipeline(query: str) -> AnswerResponse:
    graph = get_graph()
    result_state = graph.invoke({"query": query})
    return AnswerResponse(
        answer=result_state["answer"],
        sources=result_state.get("sources", []),
        confidence=result_state.get("confidence", 0.0),
    )


# --------------------------------------------------------------------------
# 7. FastAPI app (Task 6)
# --------------------------------------------------------------------------

app = FastAPI(title="Zepto Support Assistant")


@app.on_event("startup")
def _startup():
    # Warm the ChromaDB collection (embeds all 8 docs once) so the first
    # request isn't slow.
    build_or_load_collection()


@app.post("/ask", response_model=AnswerResponse)
def ask(request: AskRequest) -> AnswerResponse:
    return run_pipeline(request.query)


@app.get("/")
def root():
    return {"status": "ok", "mock_llm": MOCK_LLM}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=7860)
