"""Health check endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from backend.services.health_service import full_health_check


router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict:
    return {"status": "ok", "service": "ragqna-api"}


@router.get("/health/full")
def full_health() -> dict:
    return full_health_check()
