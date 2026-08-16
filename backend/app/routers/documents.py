import os
import shutil
import tempfile
import uuid
from datetime import datetime
from typing import List

from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from bson import ObjectId

from app.auth import get_current_user
from app.database import documents_collection
from app.models import DocumentOut
from app.rag import ingest_pdf

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentOut)
async def upload_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    document_id = str(uuid.uuid4())
    owner_id = current_user["id"]

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        num_chunks = ingest_pdf(
            file_path=tmp_path,
            owner_id=owner_id,
            document_id=document_id,
            filename=file.filename,
        )
    finally:
        os.unlink(tmp_path)

    if num_chunks == 0:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in this PDF (it may be scanned/image-only)",
        )

    doc_record = {
        "_id": ObjectId(),
        "document_ref": document_id,
        "owner_id": owner_id,
        "filename": file.filename,
        "num_chunks": num_chunks,
        "uploaded_at": datetime.utcnow(),
    }
    await documents_collection.insert_one(doc_record)

    return DocumentOut(
        id=document_id,
        filename=file.filename,
        num_chunks=num_chunks,
        uploaded_at=doc_record["uploaded_at"],
    )


@router.get("/", response_model=List[DocumentOut])
async def list_documents(current_user: dict = Depends(get_current_user)):
    cursor = documents_collection.find({"owner_id": current_user["id"]}).sort("uploaded_at", -1)
    docs = []
    async for d in cursor:
        docs.append(
            DocumentOut(
                id=d["document_ref"],
                filename=d["filename"],
                num_chunks=d["num_chunks"],
                uploaded_at=d["uploaded_at"],
            )
        )
    return docs
