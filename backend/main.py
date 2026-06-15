"""FastAPI backend entrypoint for the migrated web application."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import auth, chat, documents, health, kg
from logging_setup import setup_logging


setup_logging()


app = FastAPI(
    title="RAGQnASystem API",
    version="0.1.0",
    description="FastAPI backend for the medical KG + document RAG QA system.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api")
app.include_router(auth.router, prefix="/api/auth")
app.include_router(chat.router, prefix="/api/chat")
app.include_router(documents.router, prefix="/api/documents")
app.include_router(kg.router, prefix="/api/kg")
