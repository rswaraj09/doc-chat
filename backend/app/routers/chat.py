import json
from datetime import datetime
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from bson import ObjectId

from app.auth import get_current_user
from app.database import chats_collection, messages_collection
from app.models import ChatCreate, ChatOut, AskRequest, AskResponse, Citation, MessageOut
from app.rag import embed_text, check_semantic_cache, write_semantic_cache, retrieve_chunks, generate_answer

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/new", response_model=ChatOut)
async def create_chat(payload: ChatCreate, current_user: dict = Depends(get_current_user)):
    chat_doc = {
        "_id": ObjectId(),
        "owner_id": current_user["id"],
        "title": payload.title or "New Chat",
        "created_at": datetime.utcnow(),
    }
    await chats_collection.insert_one(chat_doc)
    return ChatOut(id=str(chat_doc["_id"]), title=chat_doc["title"], created_at=chat_doc["created_at"])


@router.get("/", response_model=List[ChatOut])
async def list_chats(current_user: dict = Depends(get_current_user)):
    cursor = chats_collection.find({"owner_id": current_user["id"]}).sort("created_at", -1)
    return [
        ChatOut(id=str(c["_id"]), title=c["title"], created_at=c["created_at"])
        async for c in cursor
    ]


@router.get("/{chat_id}/messages", response_model=List[MessageOut])
async def get_messages(chat_id: str, current_user: dict = Depends(get_current_user)):
    chat = await chats_collection.find_one({"_id": ObjectId(chat_id), "owner_id": current_user["id"]})
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    cursor = messages_collection.find({"chat_id": chat_id}).sort("created_at", 1)
    out = []
    async for m in cursor:
        out.append(
            MessageOut(
                id=str(m["_id"]),
                role=m["role"],
                content=m["content"],
                citations=[Citation(**c) for c in m.get("citations", [])] or None,
                created_at=m["created_at"],
            )
        )
    return out


@router.post("/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest, current_user: dict = Depends(get_current_user)):
    owner_id = current_user["id"]

    chat = await chats_collection.find_one({"_id": ObjectId(payload.chat_id), "owner_id": owner_id})
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    # store user message
    await messages_collection.insert_one(
        {
            "chat_id": payload.chat_id,
            "owner_id": owner_id,
            "role": "user",
            "content": payload.question,
            "citations": [],
            "created_at": datetime.utcnow(),
        }
    )

    query_embedding = embed_text(payload.question, task_type="retrieval_query")

    # 1. semantic cache check
    cached = check_semantic_cache(owner_id, query_embedding)
    if cached:
        citations = [Citation(**c) for c in json.loads(cached["citations_json"])]
        await messages_collection.insert_one(
            {
                "chat_id": payload.chat_id,
                "owner_id": owner_id,
                "role": "assistant",
                "content": cached["answer"],
                "citations": [c.model_dump() for c in citations],
                "created_at": datetime.utcnow(),
            }
        )
        return AskResponse(answer=cached["answer"], citations=citations, cached=True)

    # 2. retrieval
    chunks = retrieve_chunks(owner_id, query_embedding, document_ids=payload.document_ids)
    if not chunks:
        answer = "I don't have any documents to search yet — upload a PDF first."
        citations: List[Citation] = []
    else:
        # 3. generation
        answer = generate_answer(payload.question, chunks)
        citations = [
            Citation(
                document_id=c["document_id"],
                filename=c["filename"],
                page=c["page"],
                snippet=c["text"][:220],
            )
            for c in chunks
        ]
        # 4. write-through semantic cache
        write_semantic_cache(
            owner_id,
            payload.question,
            query_embedding,
            answer,
            json.dumps([c.model_dump() for c in citations]),
        )

    await messages_collection.insert_one(
        {
            "chat_id": payload.chat_id,
            "owner_id": owner_id,
            "role": "assistant",
            "content": answer,
            "citations": [c.model_dump() for c in citations],
            "created_at": datetime.utcnow(),
        }
    )

    return AskResponse(answer=answer, citations=citations, cached=False)
