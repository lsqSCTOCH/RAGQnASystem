"""Knowledge graph API schemas."""

from __future__ import annotations

from pydantic import BaseModel


class KGImportResponse(BaseModel):
    filename: str
    diseases: int
    entities: int
    relationships: int
    skipped: int
    status: str = "completed"


class KGImportJobItem(BaseModel):
    filename: str
    imported_by: str
    status: str
    diseases: int = 0
    entities: int = 0
    relationships: int = 0
    skipped: int = 0
    error: str = ""
    updated_at: str = ""


class KGImportJobListResponse(BaseModel):
    jobs: list[KGImportJobItem]
