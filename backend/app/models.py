from pydantic import BaseModel, EmailStr, Field
from typing import Optional, List
from datetime import datetime


# ---------- Auth ----------
class UserRegister(BaseModel):
    name: str
    email: EmailStr
    password: str = Field(min_length=6)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict


# ---------- Documents ----------
class DocumentOut(BaseModel):
    id: str
    filename: str
    num_chunks: int
    uploaded_at: datetime


# ---------- Chat ----------
class ChatCreate(BaseModel):
    title: Optional[str] = "New Chat"


class ChatOut(BaseModel):
    id: str
    title: str
    created_at: datetime


class AskRequest(BaseModel):
    chat_id: str
    question: str
    document_ids: Optional[List[str]] = None  # optionally scope to specific docs


class Citation(BaseModel):
    document_id: str
    filename: str
    page: Optional[int] = None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]
    cached: bool = False


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    citations: Optional[List[Citation]] = None
    created_at: datetime
