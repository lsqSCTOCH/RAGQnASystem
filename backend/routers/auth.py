"""Authentication endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.schemas.auth import LoginRequest, LoginResponse, UserInfo
from backend.services.auth_service import (
    AuthenticatedUser,
    authenticate_user,
    create_access_token,
    get_user_by_token,
)


router = APIRouter(tags=["auth"])
security = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> AuthenticatedUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Not authenticated")
    user = get_user_by_token(credentials.credentials)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return user


@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest) -> LoginResponse:
    user = authenticate_user(payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    token = create_access_token(user)
    return LoginResponse(
        access_token=token,
        user=UserInfo(username=user.username, is_admin=user.is_admin),
    )


@router.get("/me", response_model=UserInfo)
def me(current_user: AuthenticatedUser = Depends(get_current_user)) -> UserInfo:
    return UserInfo(username=current_user.username, is_admin=current_user.is_admin)
