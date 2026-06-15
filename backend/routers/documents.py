"""Private user document endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from backend.routers.auth import get_current_user
from backend.schemas.document import (
    DocumentDeleteResponse,
    DocumentItem,
    DocumentListResponse,
    DocumentUploadResponse,
)
from backend.services.auth_service import AuthenticatedUser
from backend.services.document_service import (
    delete_my_document,
    list_my_documents,
    upload_my_document,
)


router = APIRouter(tags=["documents"])


@router.get("", response_model=DocumentListResponse)
def list_documents(
    session_id: str = Query(..., min_length=1),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> DocumentListResponse:
    try:
        documents = [DocumentItem(**item) for item in list_my_documents(current_user, session_id)]
        return DocumentListResponse(documents=documents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取文档列表失败：{exc}") from exc


@router.post("/upload", response_model=DocumentUploadResponse)
def upload_document(
    session_id: str = Query(..., min_length=1),
    file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> DocumentUploadResponse:
    if current_user.is_admin:
        raise HTTPException(status_code=403, detail="管理员文档上传请使用知识图谱导入接口")
    try:
        result = upload_my_document(current_user, file, session_id)
        return DocumentUploadResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"文档上传或索引失败：{exc}") from exc


@router.delete("/{filename}", response_model=DocumentDeleteResponse)
def delete_document(
    filename: str,
    session_id: str = Query(..., min_length=1),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> DocumentDeleteResponse:
    if current_user.is_admin:
        raise HTTPException(status_code=403, detail="管理员不使用个人文档删除接口")
    try:
        result = delete_my_document(current_user, filename, session_id)
        return DocumentDeleteResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"删除文档失败：{exc}") from exc
