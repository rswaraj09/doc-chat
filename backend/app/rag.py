"""
Core RAG engine for DocChat.

Pipeline:
  ingest_pdf()      -> extract text per page -> chunk -> embed -> store in Chroma
  answer_question()  -> embed query -> check semantic cache -> similarity search
                         -> build grounded prompt -> call Gemini -> return answer + citations
                         -> write result into semantic cache
"""
import uuid
import hashlib
from typing import List, Optional

import chromadb
import google.generativeai as genai
from pypdf import PdfReader

from app.config import settings

genai.configure(api_key=settings.gemini_api_key)

_chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)

# One collection per data type. Metadata carries owner_id / document_id so
# multiple users' data lives in the same collection but never leaks across
# queries (every query below filters by owner_id).
_docs_collection = _chroma_client.get_or_create_collection(name="doc_chunks")
_cache_collection = _chroma_client.get_or_create_collection(name="semantic_cache")

CACHE_SIMILARITY_THRESHOLD = 0.92  # cosine similarity; higher = stricter match


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
def embed_text(text: str, task_type: str = "retrieval_document") -> List[float]:
    result = genai.embed_content(
        model=settings.gemini_embed_model,
        content=text,
        task_type=task_type,
    )
    return result["embedding"]


def embed_batch(texts: List[str], task_type: str = "retrieval_document") -> List[List[float]]:
    return [embed_text(t, task_type=task_type) for t in texts]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    """Simple sliding-window word chunker with overlap."""
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def extract_pages(file_path: str) -> List[str]:
    reader = PdfReader(file_path)
    return [page.extract_text() or "" for page in reader.pages]


def ingest_pdf(file_path: str, owner_id: str, document_id: str, filename: str) -> int:
    """Parse, chunk, embed, and store a PDF's contents. Returns chunk count."""
    pages = extract_pages(file_path)

    all_chunks, all_metadatas, all_ids = [], [], []
    for page_num, page_text in enumerate(pages, start=1):
        for chunk in chunk_text(page_text):
            if not chunk.strip():
                continue
            chunk_id = str(uuid.uuid4())
            all_chunks.append(chunk)
            all_metadatas.append(
                {
                    "owner_id": owner_id,
                    "document_id": document_id,
                    "filename": filename,
                    "page": page_num,
                }
            )
            all_ids.append(chunk_id)

    if not all_chunks:
        return 0

    embeddings = embed_batch(all_chunks, task_type="retrieval_document")
    _docs_collection.add(
        ids=all_ids,
        embeddings=embeddings,
        documents=all_chunks,
        metadatas=all_metadatas,
    )
    return len(all_chunks)


# ---------------------------------------------------------------------------
# Semantic cache
# ---------------------------------------------------------------------------
def _cache_key(owner_id: str, question: str) -> str:
    return hashlib.sha256(f"{owner_id}:{question}".encode()).hexdigest()


def check_semantic_cache(owner_id: str, question_embedding: List[float]) -> Optional[dict]:
    results = _cache_collection.query(
        query_embeddings=[question_embedding],
        n_results=1,
        where={"owner_id": owner_id},
    )
    if not results["ids"] or not results["ids"][0]:
        return None

    distance = results["distances"][0][0]  # Chroma default: cosine distance (0 = identical)
    similarity = 1 - distance
    if similarity >= CACHE_SIMILARITY_THRESHOLD:
        meta = results["metadatas"][0][0]
        return {"answer": meta["answer"], "citations_json": meta["citations_json"]}
    return None


def write_semantic_cache(owner_id: str, question: str, question_embedding: List[float],
                          answer: str, citations_json: str) -> None:
    _cache_collection.add(
        ids=[_cache_key(owner_id, question) + "-" + str(uuid.uuid4())[:8]],
        embeddings=[question_embedding],
        documents=[question],
        metadatas=[{"owner_id": owner_id, "answer": answer, "citations_json": citations_json}],
    )


# ---------------------------------------------------------------------------
# Retrieval + generation
# ---------------------------------------------------------------------------
SYSTEM_INSTRUCTION = (
    "You are DocChat, a grounded document assistant. Answer the user's question "
    "using ONLY the provided context chunks. If the context does not contain the "
    "answer, say clearly that the documents don't cover it — never invent facts. "
    "Keep answers concise and cite naturally by referring to the source when helpful."
)


def retrieve_chunks(owner_id: str, query_embedding: List[float],
                     document_ids: Optional[List[str]] = None, top_k: int = None):
    top_k = top_k or settings.top_k
    where_filter = {"owner_id": owner_id}
    if document_ids:
        where_filter = {"$and": [{"owner_id": owner_id}, {"document_id": {"$in": document_ids}}]}

    results = _docs_collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
    )
    chunks = []
    if results["ids"] and results["ids"][0]:
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            chunks.append({"text": doc, **meta})
    return chunks


def generate_answer(question: str, chunks: List[dict]) -> str:
    context_block = "\n\n".join(
        f"[Source: {c['filename']}, page {c['page']}]\n{c['text']}" for c in chunks
    )
    prompt = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"CONTEXT:\n{context_block}\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER:"
    )
    model = genai.GenerativeModel(settings.gemini_chat_model)
    response = model.generate_content(prompt)
    return response.text.strip()
