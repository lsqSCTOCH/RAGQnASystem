"""Knowledge graph administration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from backend.routers.auth import get_current_user
from backend.schemas.kg import KGImportJobItem, KGImportJobListResponse, KGImportResponse
from backend.services.auth_service import AuthenticatedUser
from backend.services.kg_service import import_kg_upload, list_import_jobs


router = APIRouter(tags=["kg"])


def require_admin(current_user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
    if not current_user.is_admin:
        raise HTTPException(status_code=403, detail="仅管理员可访问知识图谱管理接口")
    return current_user


@router.get("/import-jobs", response_model=KGImportJobListResponse)
def get_import_jobs(
    limit: int = Query(default=20, ge=1, le=100),
    current_user: AuthenticatedUser = Depends(require_admin),
) -> KGImportJobListResponse:
    try:
        jobs = [KGImportJobItem(**item) for item in list_import_jobs(limit=limit)]
        return KGImportJobListResponse(jobs=jobs)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取知识图谱导入记录失败：{exc}") from exc


@router.post("/import", response_model=KGImportResponse)
def import_kg(
    file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(require_admin),
) -> KGImportResponse:
    try:
        result = import_kg_upload(current_user, file)
        return KGImportResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"知识图谱导入失败：{exc}") from exc
