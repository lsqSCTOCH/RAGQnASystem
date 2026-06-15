"""聊天历史 PostgreSQL 持久化。

参考 SuperMew 的 ``backend/chat/storage.py``，但适配当前项目：

* 登录仍使用现有 JSON 文件，不在本阶段迁移认证；
* PostgreSQL 中按用户名自动补齐 User 记录；
* 每个 Streamlit 对话窗口对应一个 ChatSession；
* ChatMessage.metadata_json 保存实体、意图、KG 证据、文档证据、RAG trace、Query Router 等调试信息。
"""

from __future__ import annotations

import logging
from datetime import datetime
from uuid import uuid4

from db.database import SessionLocal, init_db
from db.models import ChatMessage, ChatSession, User

logger = logging.getLogger(__name__)


class ChatStorage:
    """对话存储服务。"""

    def ensure_user(self, username: str, is_admin: bool = False) -> User:
        init_db()
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.username == username).first()
            if user:
                return user
            user = User(
                username=username,
                password_hash="managed-by-json-login",
                role="admin" if is_admin else "user",
            )
            db.add(user)
            db.commit()
            db.refresh(user)
            return user
        finally:
            db.close()

    def is_available(self, username: str, is_admin: bool = False) -> bool:
        try:
            self.ensure_user(username, is_admin=is_admin)
            return True
        except Exception:
            logger.exception("Chat storage is unavailable")
            return False

    def create_session(self, username: str, is_admin: bool = False, title: str = "新对话") -> str:
        try:
            user = self.ensure_user(username, is_admin=is_admin)
        except Exception:
            logger.exception("Failed to create chat session; using local id only")
            return f"local-{uuid4().hex[:12]}"
        session_id = f"chat-{uuid4().hex[:12]}"
        db = SessionLocal()
        try:
            session = ChatSession(
                user_id=user.id,
                session_id=session_id,
                metadata_json={"title": title},
            )
            db.add(session)
            db.commit()
            return session_id
        finally:
            db.close()

    def ensure_session(
        self,
        username: str,
        session_id: str,
        is_admin: bool = False,
        title: str = "新对话",
    ) -> None:
        user = self.ensure_user(username, is_admin=is_admin)
        db = SessionLocal()
        try:
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if session:
                return
            db.add(ChatSession(
                user_id=user.id,
                session_id=session_id,
                metadata_json={"title": title},
            ))
            db.commit()
        finally:
            db.close()

    def list_sessions(self, username: str, is_admin: bool = False) -> list[dict]:
        try:
            user = self.ensure_user(username, is_admin=is_admin)
        except Exception:
            logger.exception("Failed to list chat sessions")
            return []
        db = SessionLocal()
        try:
            sessions = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id)
                .order_by(ChatSession.updated_at.desc())
                .all()
            )
            rows: list[dict] = []
            for session in sessions:
                message_count = (
                    db.query(ChatMessage)
                    .filter(ChatMessage.session_ref_id == session.id)
                    .count()
                )
                metadata = session.metadata_json or {}
                rows.append({
                    "session_id": session.session_id,
                    "title": metadata.get("title") or session.session_id,
                    "updated_at": session.updated_at.isoformat(),
                    "message_count": message_count,
                })
            return rows
        finally:
            db.close()

    def load_messages(self, username: str, session_id: str, is_admin: bool = False) -> list[dict]:
        try:
            user = self.ensure_user(username, is_admin=is_admin)
        except Exception:
            logger.exception("Failed to load chat messages")
            return []
        db = SessionLocal()
        try:
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return []
            messages = (
                db.query(ChatMessage)
                .filter(ChatMessage.session_ref_id == session.id)
                .order_by(ChatMessage.id.asc())
                .all()
            )
            return [
                {
                    "role": message.message_type,
                    "content": message.content,
                    **(message.metadata_json or {}),
                }
                for message in messages
            ]
        finally:
            db.close()

    def load_recent_messages(
        self,
        username: str,
        session_id: str,
        limit: int = 6,
        is_admin: bool = False,
    ) -> list[dict]:
        """读取最近 N 条消息，按时间正序返回，用作短期记忆。"""
        if limit <= 0:
            return []
        try:
            user = self.ensure_user(username, is_admin=is_admin)
        except Exception:
            logger.exception("Failed to load recent chat messages")
            return []
        db = SessionLocal()
        try:
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return []
            messages = (
                db.query(ChatMessage)
                .filter(ChatMessage.session_ref_id == session.id)
                .order_by(ChatMessage.id.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "role": message.message_type,
                    "content": message.content,
                    **(message.metadata_json or {}),
                }
                for message in reversed(messages)
            ]
        finally:
            db.close()

    def get_session_metadata(
        self,
        username: str,
        session_id: str,
        is_admin: bool = False,
    ) -> dict:
        """读取会话 metadata，例如 title / persistent_note。"""
        try:
            user = self.ensure_user(username, is_admin=is_admin)
        except Exception:
            logger.exception("Failed to load session metadata")
            return {}
        db = SessionLocal()
        try:
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            return dict(session.metadata_json or {}) if session else {}
        finally:
            db.close()

    def update_session_metadata(
        self,
        username: str,
        session_id: str,
        metadata_update: dict,
        is_admin: bool = False,
    ) -> None:
        """合并更新会话 metadata。"""
        try:
            user = self.ensure_user(username, is_admin=is_admin)
        except Exception:
            logger.exception("Failed to update session metadata")
            return
        db = SessionLocal()
        try:
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return
            metadata = dict(session.metadata_json or {})
            metadata.update(metadata_update or {})
            session.metadata_json = metadata
            session.updated_at = datetime.utcnow()
            db.commit()
        except Exception:
            db.rollback()
            logger.exception("Failed to update session metadata")
        finally:
            db.close()

    def delete_session(self, username: str, session_id: str, is_admin: bool = False) -> bool:
        """删除当前用户自己的一个会话及其消息。"""
        try:
            user = self.ensure_user(username, is_admin=is_admin)
        except Exception:
            logger.exception("Failed to delete chat session")
            return False
        db = SessionLocal()
        try:
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return False
            db.delete(session)
            db.commit()
            return True
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def append_message(
        self,
        username: str,
        session_id: str,
        role: str,
        content: str,
        metadata: dict | None = None,
        is_admin: bool = False,
    ) -> None:
        try:
            user = self.ensure_user(username, is_admin=is_admin)
        except Exception:
            logger.exception("Failed to append chat message")
            return
        db = SessionLocal()
        try:
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                session = ChatSession(
                    user_id=user.id,
                    session_id=session_id,
                    metadata_json={"title": content[:30] if role == "user" else "新对话"},
                )
                db.add(session)
                db.flush()

            db.add(ChatMessage(
                session_ref_id=session.id,
                message_type=role,
                content=content,
                metadata_json=metadata or {},
            ))
            session.updated_at = datetime.utcnow()
            if role == "user":
                existing = dict(session.metadata_json or {})
                if not existing.get("title") or existing.get("title") == "新对话":
                    existing["title"] = content[:30]
                    session.metadata_json = existing
            db.commit()
        finally:
            db.close()


chat_storage = ChatStorage()
