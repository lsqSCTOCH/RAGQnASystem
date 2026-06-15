"""Authentication helpers for the FastAPI backend.

The first migration phase deliberately reuses the original JSON credentials
file. Tokens are in-memory and suitable for local development only.
"""

from __future__ import annotations

from dataclasses import dataclass
from secrets import token_urlsafe

from user_data_storage import read_credentials, storage_file


@dataclass(frozen=True)
class AuthenticatedUser:
    username: str
    is_admin: bool = False


_tokens: dict[str, AuthenticatedUser] = {}


def authenticate_user(username: str, password: str) -> AuthenticatedUser | None:
    credentials = read_credentials(storage_file)
    user_cred = credentials.get(username)
    if not user_cred or user_cred.password != password:
        return None
    return AuthenticatedUser(username=username, is_admin=user_cred.is_admin)


def create_access_token(user: AuthenticatedUser) -> str:
    token = token_urlsafe(32)
    _tokens[token] = user
    return token


def get_user_by_token(token: str) -> AuthenticatedUser | None:
    return _tokens.get(token)
