"""User-scoped chat history persistence (local filesystem and DynamoDB single-table).

Every chat is strictly partitioned by ``user_id`` so no user can list, read,
modify, or delete another user's chats.
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import boto3
from boto3.dynamodb.conditions import Key
from pydantic import BaseModel, Field

from paper_core.models import StructuredAnswer, VisualEvidence


class ChatMessageRecord(BaseModel):
    """Single user or assistant message persisted in a chat session."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    role: Literal["user", "assistant"]
    content: str = ""
    structured_answer: StructuredAnswer | None = None
    visuals: list[VisualEvidence] = Field(default_factory=list)
    trace_count: int | None = None
    model_id: str | None = None
    decisions: dict[str, Any] | None = None
    created_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


class ChatSummary(BaseModel):
    """Lightweight chat list item returned to the owning user (never includes user_id)."""

    session_id: str
    title: str = "New chat"
    message_count: int = 0
    created_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    updated_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    last_message_preview: str = ""


class ChatDetail(ChatSummary):
    """Full chat record with all persisted messages and latest session notebook/state."""

    messages: list[ChatMessageRecord] = Field(default_factory=list)
    notebooks: dict[str, str] = Field(default_factory=dict)
    session_state: dict[str, Any] = Field(default_factory=dict)
    stash: dict[str, Any] = Field(default_factory=dict)


def _derive_chat_title(text: str) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return "New chat"
    return cleaned if len(cleaned) <= 72 else f"{cleaned[:69].rstrip()}..."


def _compact_visuals(visuals: list[VisualEvidence]) -> list[VisualEvidence]:
    """Strip large inline base64 data URLs when an image_url is available to stay well under 400 KB."""
    compacted: list[VisualEvidence] = []
    for visual in visuals[:6]:
        if visual.image_url and visual.image_data_url and len(visual.image_data_url) > 16_000:
            compacted.append(visual.model_copy(update={"image_data_url": ""}))
        else:
            compacted.append(visual)
    return compacted


def _compact_message(msg: ChatMessageRecord) -> ChatMessageRecord:
    visuals = _compact_visuals(msg.visuals)
    sa = msg.structured_answer
    if sa is not None and sa.visuals:
        sa = sa.model_copy(update={"visuals": _compact_visuals(sa.visuals)})
    return msg.model_copy(
        update={
            "content": msg.content[:24_000],
            "visuals": visuals,
            "structured_answer": sa,
        }
    )


def _compact_notebooks(notebooks: dict[str, str] | None) -> dict[str, str]:
    if not notebooks:
        return {}
    return {str(k)[:120]: str(v)[:16_000] for k, v in list(notebooks.items())[:20]}


class ChatStore(ABC):
    """Persistence contract for strictly user-isolated chat histories."""

    @abstractmethod
    def list_chats(self, user_id: str, limit: int = 50) -> list[ChatSummary]:
        raise NotImplementedError

    @abstractmethod
    def get_chat(self, user_id: str, session_id: str) -> ChatDetail | None:
        raise NotImplementedError

    @abstractmethod
    def append_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        user_message: ChatMessageRecord,
        assistant_message: ChatMessageRecord,
        notebooks: dict[str, str] | None = None,
        session_state: dict[str, Any] | None = None,
        stash: dict[str, Any] | None = None,
    ) -> ChatDetail:
        raise NotImplementedError

    @abstractmethod
    def delete_chat(self, user_id: str, session_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def delete_all_chats(self, user_id: str) -> int:
        raise NotImplementedError


class LocalChatStore(ChatStore):
    """Filesystem-backed ChatStore partitioned by hashed user_id for local dev and tests."""

    def __init__(self, data_dir: str | Path) -> None:
        self._root = Path(data_dir) / "chats"
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _user_dir(self, user_id: str) -> Path:
        digest = hashlib.sha256((user_id or "anonymous").encode("utf-8")).hexdigest()[:24]
        path = self._root / digest
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _chat_path(self, user_id: str, session_id: str) -> Path:
        safe = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
        if not safe:
            safe = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:24]
        return self._user_dir(user_id) / f"{safe}.json"

    def list_chats(self, user_id: str, limit: int = 50) -> list[ChatSummary]:
        with self._lock:
            items: list[ChatSummary] = []
            for path in self._user_dir(user_id).glob("*.json"):
                detail = ChatDetail.model_validate_json(path.read_text(encoding="utf-8"))
                items.append(
                    ChatSummary(
                        session_id=detail.session_id,
                        title=detail.title,
                        message_count=detail.message_count,
                        created_at_ms=detail.created_at_ms,
                        updated_at_ms=detail.updated_at_ms,
                        last_message_preview=detail.last_message_preview,
                    )
                )
            items.sort(key=lambda c: c.updated_at_ms, reverse=True)
            return items[: max(1, min(limit, 100))]

    def get_chat(self, user_id: str, session_id: str) -> ChatDetail | None:
        with self._lock:
            path = self._chat_path(user_id, session_id)
            if not path.exists():
                return None
            return ChatDetail.model_validate_json(path.read_text(encoding="utf-8"))

    def append_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        user_message: ChatMessageRecord,
        assistant_message: ChatMessageRecord,
        notebooks: dict[str, str] | None = None,
        session_state: dict[str, Any] | None = None,
        stash: dict[str, Any] | None = None,
    ) -> ChatDetail:
        with self._lock:
            existing = self.get_chat(user_id, session_id)
            now_ms = int(time.time() * 1000)
            u_msg = _compact_message(user_message)
            a_msg = _compact_message(assistant_message)
            next_notebooks = (
                _compact_notebooks(notebooks)
                if notebooks is not None
                else (existing.notebooks if existing is not None else {})
            )
            next_state = (
                dict(session_state)
                if session_state is not None
                else (existing.session_state if existing is not None else {})
            )
            next_stash = (
                dict(stash)
                if stash is not None
                else (existing.stash if existing is not None else {})
            )
            if existing is None:
                messages = [u_msg, a_msg]
                detail = ChatDetail(
                    session_id=session_id,
                    title=_derive_chat_title(u_msg.content),
                    message_count=len(messages),
                    created_at_ms=u_msg.created_at_ms or now_ms,
                    updated_at_ms=a_msg.created_at_ms or now_ms,
                    last_message_preview=_derive_chat_title(a_msg.content or u_msg.content),
                    messages=messages,
                    notebooks=next_notebooks,
                    session_state=next_state,
                    stash=next_stash,
                )
            else:
                messages = [*existing.messages, u_msg, a_msg][-80:]
                detail = existing.model_copy(
                    update={
                        "message_count": len(messages),
                        "updated_at_ms": a_msg.created_at_ms or now_ms,
                        "last_message_preview": _derive_chat_title(a_msg.content or u_msg.content),
                        "messages": messages,
                        "notebooks": next_notebooks,
                        "session_state": next_state,
                        "stash": next_stash,
                    }
                )
            self._chat_path(user_id, session_id).write_text(
                detail.model_dump_json(indent=2),
                encoding="utf-8",
            )
            return detail

    def delete_chat(self, user_id: str, session_id: str) -> bool:
        with self._lock:
            path = self._chat_path(user_id, session_id)
            if not path.exists():
                return False
            path.unlink()
            return True

    def delete_all_chats(self, user_id: str) -> int:
        with self._lock:
            user_dir = self._user_dir(user_id)
            deleted = 0
            for path in user_dir.glob("*.json"):
                path.unlink(missing_ok=True)
                deleted += 1
            return deleted


class DynamoDBChatStore(ChatStore):
    """DynamoDB-backed ChatStore reusing the SessionsTable PK/SK + GSI1 with per-user isolation."""

    def __init__(
        self,
        *,
        table_name: str,
        region_name: str = "us-east-1",
        dynamodb_resource: Any | None = None,
    ) -> None:
        self._ddb = dynamodb_resource or boto3.resource("dynamodb", region_name=region_name)
        self._table = self._ddb.Table(table_name)

    @staticmethod
    def _pk(user_id: str) -> str:
        return f"USER_CHAT#{user_id}"

    @staticmethod
    def _sk(session_id: str) -> str:
        return f"CHAT#{session_id}"

    @staticmethod
    def _gsi1pk(user_id: str) -> str:
        return f"USER_CHATS#{user_id}"

    def list_chats(self, user_id: str, limit: int = 50) -> list[ChatSummary]:
        resp = self._table.query(
            IndexName="GSI1",
            KeyConditionExpression=Key("GSI1PK").eq(self._gsi1pk(user_id)),
            ScanIndexForward=False,
            Limit=max(1, min(limit, 100)),
        )
        summaries: list[ChatSummary] = []
        for item in resp.get("Items", []):
            raw_summary = item.get("summary_json")
            if raw_summary:
                summaries.append(ChatSummary.model_validate_json(raw_summary))
            elif item.get("chat_json"):
                detail = ChatDetail.model_validate_json(item["chat_json"])
                summaries.append(
                    ChatSummary(
                        session_id=detail.session_id,
                        title=detail.title,
                        message_count=detail.message_count,
                        created_at_ms=detail.created_at_ms,
                        updated_at_ms=detail.updated_at_ms,
                        last_message_preview=detail.last_message_preview,
                    )
                )
        return summaries

    def get_chat(self, user_id: str, session_id: str) -> ChatDetail | None:
        item = self._table.get_item(
            Key={"PK": self._pk(user_id), "SK": self._sk(session_id)}
        ).get("Item")
        if not item or "chat_json" not in item:
            return None
        return ChatDetail.model_validate_json(item["chat_json"])

    def append_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        user_message: ChatMessageRecord,
        assistant_message: ChatMessageRecord,
        notebooks: dict[str, str] | None = None,
        session_state: dict[str, Any] | None = None,
        stash: dict[str, Any] | None = None,
    ) -> ChatDetail:
        existing = self.get_chat(user_id, session_id)
        now_ms = int(time.time() * 1000)
        u_msg = _compact_message(user_message)
        a_msg = _compact_message(assistant_message)
        next_notebooks = (
            _compact_notebooks(notebooks)
            if notebooks is not None
            else (existing.notebooks if existing is not None else {})
        )
        next_state = (
            dict(session_state)
            if session_state is not None
            else (existing.session_state if existing is not None else {})
        )
        next_stash = (
            dict(stash)
            if stash is not None
            else (existing.stash if existing is not None else {})
        )
        if existing is None:
            messages = [u_msg, a_msg]
            detail = ChatDetail(
                session_id=session_id,
                title=_derive_chat_title(u_msg.content),
                message_count=len(messages),
                created_at_ms=u_msg.created_at_ms or now_ms,
                updated_at_ms=a_msg.created_at_ms or now_ms,
                last_message_preview=_derive_chat_title(a_msg.content or u_msg.content),
                messages=messages,
                notebooks=next_notebooks,
                session_state=next_state,
                stash=next_stash,
            )
        else:
            messages = [*existing.messages, u_msg, a_msg][-60:]
            detail = existing.model_copy(
                update={
                    "message_count": len(messages),
                    "updated_at_ms": a_msg.created_at_ms or now_ms,
                    "last_message_preview": _derive_chat_title(a_msg.content or u_msg.content),
                    "messages": messages,
                    "notebooks": next_notebooks,
                    "session_state": next_state,
                    "stash": next_stash,
                }
            )

        # Ensure serialized JSON stays safely under DynamoDB's 400 KB item limit
        serialized = detail.model_dump_json()
        while len(serialized.encode("utf-8")) > 340_000 and len(detail.messages) > 2:
            detail = detail.model_copy(
                update={
                    "messages": detail.messages[2:],
                    "message_count": len(detail.messages) - 2,
                }
            )
            serialized = detail.model_dump_json()

        summary = ChatSummary(
            session_id=detail.session_id,
            title=detail.title,
            message_count=detail.message_count,
            created_at_ms=detail.created_at_ms,
            updated_at_ms=detail.updated_at_ms,
            last_message_preview=detail.last_message_preview,
        )
        self._table.put_item(
            Item={
                "PK": self._pk(user_id),
                "SK": self._sk(session_id),
                "GSI1PK": self._gsi1pk(user_id),
                "GSI1SK": f"TS#{detail.updated_at_ms:013d}#{session_id}",
                "session_id": session_id,
                "summary_json": summary.model_dump_json(),
                "chat_json": serialized,
            }
        )
        return detail

    def delete_chat(self, user_id: str, session_id: str) -> bool:
        existing = self.get_chat(user_id, session_id)
        if existing is None:
            return False
        self._table.delete_item(
            Key={"PK": self._pk(user_id), "SK": self._sk(session_id)}
        )
        return True

    def delete_all_chats(self, user_id: str) -> int:
        deleted = 0
        exclusive_start_key: dict[str, Any] | None = None
        pk = self._pk(user_id)
        while True:
            query_kwargs: dict[str, Any] = {
                "KeyConditionExpression": Key("PK").eq(pk),
                "ProjectionExpression": "PK, SK",
            }
            if exclusive_start_key:
                query_kwargs["ExclusiveStartKey"] = exclusive_start_key
            resp = self._table.query(**query_kwargs)
            items = resp.get("Items", [])
            for item in items:
                self._table.delete_item(Key={"PK": item["PK"], "SK": item["SK"]})
                deleted += 1
            exclusive_start_key = resp.get("LastEvaluatedKey")
            if not exclusive_start_key:
                break
        return deleted
