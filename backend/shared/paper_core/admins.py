"""Admin role management and Cognito user directory backed by DynamoDB or local JSON.

Design goals:
- Fail-closed authorization: only explicitly designated admins (Cognito ``admin`` group,
  DynamoDB/local ``AdminStore`` role grant, or configured ``ADMIN_EMAILS`` / ``ADMIN_USER_IDS``)
  are granted admin access.
- Immediate effect: promoting or demoting a user takes effect immediately via ``AdminStore``
  (plus live Cognito group sync when Cognito is configured), without waiting for 1-hour JWT expiry.
- Zero hardcoded user emails or credentials in source code.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import boto3
from boto3.dynamodb.conditions import Key
from pydantic import BaseModel, Field

from paper_core.auth import AuthenticatedUser

logger = logging.getLogger(__name__)

AdminSource = Literal["cognito_group", "role_store", "bootstrap_env", "local_dev", "none"]

DEFAULT_ADMIN_GROUP_NAME = "admin"


class AdminUserRecord(BaseModel):
    """Combined user directory + admin role record returned to the Admin Panel."""

    user_id: str
    email: str = ""
    username: str = ""
    status: str = "CONFIRMED"
    enabled: bool = True
    is_admin: bool = False
    admin_source: AdminSource = "none"
    granted_by: str = ""
    granted_at_ms: int | None = None
    created_at_ms: int | None = None
    last_seen_at_ms: int | None = None
    can_demote: bool = True


class AdminGrantRecord(BaseModel):
    """Persisted admin grant in DynamoDB or local storage."""

    user_id: str = ""
    email: str = ""
    granted_by: str = ""
    granted_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


class UserDirectoryEntry(BaseModel):
    """Lightweight user directory record captured on authenticated activity (fallback/supplement)."""

    user_id: str
    email: str = ""
    username: str = ""
    last_seen_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


def _norm_email(value: str | None) -> str:
    return (value or "").strip().lower()


def _parse_csv_set(raw: str | None, *, lower: bool = False) -> set[str]:
    if not raw:
        return set()
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return {item.lower() for item in items} if lower else set(items)


class AdminStore(ABC):
    """Persistence contract for admin role grants and user directory entries."""

    @abstractmethod
    def get_grant_by_user_id(self, user_id: str) -> AdminGrantRecord | None:
        raise NotImplementedError

    @abstractmethod
    def get_grant_by_email(self, email: str) -> AdminGrantRecord | None:
        raise NotImplementedError

    @abstractmethod
    def list_grants(self) -> list[AdminGrantRecord]:
        raise NotImplementedError

    @abstractmethod
    def grant_admin(
        self,
        *,
        user_id: str = "",
        email: str = "",
        granted_by: str = "",
    ) -> AdminGrantRecord:
        raise NotImplementedError

    @abstractmethod
    def revoke_admin(self, *, user_id: str = "", email: str = "") -> bool:
        raise NotImplementedError

    @abstractmethod
    def record_user_seen(
        self,
        *,
        user_id: str,
        email: str = "",
        username: str = "",
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def list_seen_users(self) -> list[UserDirectoryEntry]:
        raise NotImplementedError


class LocalAdminStore(AdminStore):
    """JSON-backed AdminStore for local development and unit tests."""

    def __init__(self, data_dir: str | Path) -> None:
        self._dir = Path(data_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "admins.json"
        self._lock = threading.RLock()

    def _load(self) -> dict[str, Any]:
        if not self._path.exists():
            return {"grants_by_id": {}, "grants_by_email": {}, "users": {}}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                raw.setdefault("grants_by_id", {})
                raw.setdefault("grants_by_email", {})
                raw.setdefault("users", {})
                return raw
        except Exception:
            pass
        return {"grants_by_id": {}, "grants_by_email": {}, "users": {}}

    def _save(self, payload: dict[str, Any]) -> None:
        self._path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_grant_by_user_id(self, user_id: str) -> AdminGrantRecord | None:
        uid = (user_id or "").strip()
        if not uid:
            return None
        with self._lock:
            raw = self._load()["grants_by_id"].get(uid)
            return AdminGrantRecord.model_validate(raw) if isinstance(raw, dict) else None

    def get_grant_by_email(self, email: str) -> AdminGrantRecord | None:
        em = _norm_email(email)
        if not em:
            return None
        with self._lock:
            raw = self._load()["grants_by_email"].get(em)
            return AdminGrantRecord.model_validate(raw) if isinstance(raw, dict) else None

    def list_grants(self) -> list[AdminGrantRecord]:
        with self._lock:
            data = self._load()
            seen_keys: set[tuple[str, str]] = set()
            out: list[AdminGrantRecord] = []
            for bucket in (data["grants_by_id"], data["grants_by_email"]):
                for raw in bucket.values():
                    if not isinstance(raw, dict):
                        continue
                    try:
                        rec = AdminGrantRecord.model_validate(raw)
                    except Exception:
                        continue
                    key = (rec.user_id.strip(), _norm_email(rec.email))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        out.append(rec)
            return out

    def grant_admin(
        self,
        *,
        user_id: str = "",
        email: str = "",
        granted_by: str = "",
    ) -> AdminGrantRecord:
        uid = (user_id or "").strip()
        em = _norm_email(email)
        rec = AdminGrantRecord(
            user_id=uid,
            email=em,
            granted_by=(granted_by or "").strip(),
            granted_at_ms=int(time.time() * 1000),
        )
        with self._lock:
            data = self._load()
            if uid:
                data["grants_by_id"][uid] = rec.model_dump()
            if em:
                data["grants_by_email"][em] = rec.model_dump()
            self._save(data)
        return rec

    def revoke_admin(self, *, user_id: str = "", email: str = "") -> bool:
        uid = (user_id or "").strip()
        em = _norm_email(email)
        removed = False
        with self._lock:
            data = self._load()
            if uid and uid in data["grants_by_id"]:
                existing = data["grants_by_id"].pop(uid)
                removed = True
                if isinstance(existing, dict) and not em:
                    em = _norm_email(existing.get("email"))
            if em and em in data["grants_by_email"]:
                existing = data["grants_by_email"].pop(em)
                removed = True
                if isinstance(existing, dict) and not uid:
                    other_uid = str(existing.get("user_id") or "").strip()
                    if other_uid:
                        data["grants_by_id"].pop(other_uid, None)
            if removed:
                self._save(data)
        return removed

    def record_user_seen(
        self,
        *,
        user_id: str,
        email: str = "",
        username: str = "",
    ) -> None:
        uid = (user_id or "").strip()
        if not uid or uid == "anonymous":
            return
        now_ms = int(time.time() * 1000)
        with self._lock:
            data = self._load()
            existing = data["users"].get(uid) if isinstance(data["users"].get(uid), dict) else {}
            data["users"][uid] = {
                "user_id": uid,
                "email": _norm_email(email) or str(existing.get("email") or ""),
                "username": (username or "").strip() or str(existing.get("username") or ""),
                "last_seen_at_ms": now_ms,
            }
            self._save(data)

    def list_seen_users(self) -> list[UserDirectoryEntry]:
        with self._lock:
            users_map = self._load().get("users", {})
            out: list[UserDirectoryEntry] = []
            for raw in users_map.values():
                if isinstance(raw, dict):
                    try:
                        out.append(UserDirectoryEntry.model_validate(raw))
                    except Exception:
                        continue
            out.sort(key=lambda u: u.last_seen_at_ms, reverse=True)
            return out


class DynamoDBAdminStore(AdminStore):
    """DynamoDB-backed AdminStore reusing the existing single-table ``sessions_table`` + GSI1."""

    def __init__(
        self,
        *,
        table_name: str,
        region_name: str = "us-east-1",
        dynamodb_resource: Any | None = None,
    ) -> None:
        self._ddb = dynamodb_resource or boto3.resource("dynamodb", region_name=region_name)
        self._table = self._ddb.Table(table_name)

    def get_grant_by_user_id(self, user_id: str) -> AdminGrantRecord | None:
        uid = (user_id or "").strip()
        if not uid:
            return None
        try:
            item = self._table.get_item(
                Key={"PK": f"ADMIN_ROLE#{uid}", "SK": "META"}
            ).get("Item")
        except Exception as exc:
            logger.warning("Failed reading admin grant for user_id=%s: %s", uid, exc)
            return None
        if not item:
            return None
        return AdminGrantRecord(
            user_id=str(item.get("user_id") or uid),
            email=str(item.get("email") or ""),
            granted_by=str(item.get("granted_by") or ""),
            granted_at_ms=int(item.get("granted_at_ms") or 0),
        )

    def get_grant_by_email(self, email: str) -> AdminGrantRecord | None:
        em = _norm_email(email)
        if not em:
            return None
        try:
            item = self._table.get_item(
                Key={"PK": f"ADMIN_EMAIL#{em}", "SK": "META"}
            ).get("Item")
        except Exception as exc:
            logger.warning("Failed reading admin email grant: %s", exc)
            return None
        if not item:
            return None
        return AdminGrantRecord(
            user_id=str(item.get("user_id") or ""),
            email=str(item.get("email") or em),
            granted_by=str(item.get("granted_by") or ""),
            granted_at_ms=int(item.get("granted_at_ms") or 0),
        )

    def list_grants(self) -> list[AdminGrantRecord]:
        out: list[AdminGrantRecord] = []
        seen: set[tuple[str, str]] = set()
        for gsi_pk in ("ADMIN_ROLES", "ADMIN_EMAILS"):
            last_key = None
            while True:
                kwargs: dict[str, Any] = {
                    "IndexName": "GSI1",
                    "KeyConditionExpression": Key("GSI1PK").eq(gsi_pk),
                    "Limit": 200,
                }
                if last_key is not None:
                    kwargs["ExclusiveStartKey"] = last_key
                try:
                    resp = self._table.query(**kwargs)
                except Exception as exc:
                    logger.warning("Failed listing admin grants (%s): %s", gsi_pk, exc)
                    break
                for item in resp.get("Items", []):
                    rec = AdminGrantRecord(
                        user_id=str(item.get("user_id") or ""),
                        email=_norm_email(item.get("email")),
                        granted_by=str(item.get("granted_by") or ""),
                        granted_at_ms=int(item.get("granted_at_ms") or 0),
                    )
                    key = (rec.user_id.strip(), rec.email)
                    if key not in seen:
                        seen.add(key)
                        out.append(rec)
                last_key = resp.get("LastEvaluatedKey")
                if not last_key:
                    break
        return out

    def grant_admin(
        self,
        *,
        user_id: str = "",
        email: str = "",
        granted_by: str = "",
    ) -> AdminGrantRecord:
        uid = (user_id or "").strip()
        em = _norm_email(email)
        now_ms = int(time.time() * 1000)
        rec = AdminGrantRecord(
            user_id=uid,
            email=em,
            granted_by=(granted_by or "").strip(),
            granted_at_ms=now_ms,
        )
        if uid:
            self._table.put_item(
                Item={
                    "PK": f"ADMIN_ROLE#{uid}",
                    "SK": "META",
                    "GSI1PK": "ADMIN_ROLES",
                    "GSI1SK": f"USER#{uid}",
                    "user_id": uid,
                    "email": em,
                    "granted_by": rec.granted_by,
                    "granted_at_ms": now_ms,
                }
            )
        if em:
            self._table.put_item(
                Item={
                    "PK": f"ADMIN_EMAIL#{em}",
                    "SK": "META",
                    "GSI1PK": "ADMIN_EMAILS",
                    "GSI1SK": f"EMAIL#{em}",
                    "user_id": uid,
                    "email": em,
                    "granted_by": rec.granted_by,
                    "granted_at_ms": now_ms,
                }
            )
        return rec

    def revoke_admin(self, *, user_id: str = "", email: str = "") -> bool:
        uid = (user_id or "").strip()
        em = _norm_email(email)
        removed = False
        if uid:
            existing = self.get_grant_by_user_id(uid)
            if existing is not None:
                removed = True
                if not em and existing.email:
                    em = _norm_email(existing.email)
            self._table.delete_item(Key={"PK": f"ADMIN_ROLE#{uid}", "SK": "META"})
        if em:
            existing_em = self.get_grant_by_email(em)
            if existing_em is not None:
                removed = True
                if not uid and existing_em.user_id:
                    self._table.delete_item(
                        Key={"PK": f"ADMIN_ROLE#{existing_em.user_id}", "SK": "META"}
                    )
            self._table.delete_item(Key={"PK": f"ADMIN_EMAIL#{em}", "SK": "META"})
        return removed

    def record_user_seen(
        self,
        *,
        user_id: str,
        email: str = "",
        username: str = "",
    ) -> None:
        uid = (user_id or "").strip()
        if not uid or uid == "anonymous":
            return
        now_ms = int(time.time() * 1000)
        try:
            self._table.put_item(
                Item={
                    "PK": f"USER_DIR#{uid}",
                    "SK": "META",
                    "GSI1PK": "USER_DIR",
                    "GSI1SK": f"USER#{uid}",
                    "user_id": uid,
                    "email": _norm_email(email),
                    "username": (username or "").strip(),
                    "last_seen_at_ms": now_ms,
                }
            )
        except Exception as exc:
            logger.debug("Skipping non-fatal USER_DIR write for %s: %s", uid, exc)

    def list_seen_users(self) -> list[UserDirectoryEntry]:
        out: list[UserDirectoryEntry] = []
        last_key = None
        while len(out) < 500:
            kwargs: dict[str, Any] = {
                "IndexName": "GSI1",
                "KeyConditionExpression": Key("GSI1PK").eq("USER_DIR"),
                "Limit": 200,
            }
            if last_key is not None:
                kwargs["ExclusiveStartKey"] = last_key
            try:
                resp = self._table.query(**kwargs)
            except Exception as exc:
                logger.warning("Failed listing USER_DIR entries: %s", exc)
                break
            for item in resp.get("Items", []):
                uid = str(item.get("user_id") or "").strip()
                if not uid:
                    continue
                out.append(
                    UserDirectoryEntry(
                        user_id=uid,
                        email=_norm_email(item.get("email")),
                        username=str(item.get("username") or ""),
                        last_seen_at_ms=int(item.get("last_seen_at_ms") or 0),
                    )
                )
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        out.sort(key=lambda u: u.last_seen_at_ms, reverse=True)
        return out


class AdminService:
    """Resolves admin status and manages user promotions across AdminStore + Cognito."""

    def __init__(
        self,
        *,
        store: AdminStore,
        enforce_auth: bool = True,
        cognito_user_pool_id: str = "",
        admin_group_name: str = DEFAULT_ADMIN_GROUP_NAME,
        bootstrap_admin_emails: set[str] | None = None,
        bootstrap_admin_user_ids: set[str] | None = None,
        cognito_client: Any | None = None,
        region_name: str = "us-east-1",
        cache_ttl_s: float = 30.0,
    ) -> None:
        self.store = store
        self.enforce_auth = enforce_auth
        self.user_pool_id = (cognito_user_pool_id or "").strip()
        self.admin_group_name = (admin_group_name or DEFAULT_ADMIN_GROUP_NAME).strip()
        self.bootstrap_emails = (
            {_norm_email(e) for e in bootstrap_admin_emails if _norm_email(e)}
            if bootstrap_admin_emails is not None
            else _parse_csv_set(os.getenv("ADMIN_EMAILS"), lower=True)
        )
        self.bootstrap_user_ids = (
            {u.strip() for u in bootstrap_admin_user_ids if u.strip()}
            if bootstrap_admin_user_ids is not None
            else _parse_csv_set(os.getenv("ADMIN_USER_IDS"), lower=False)
        )
        self._cognito_client = cognito_client
        self._region_name = region_name
        self._cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._lock = threading.RLock()
        self._identity_cache: dict[str, tuple[float, str, str]] = {}
        self._admin_cache: dict[str, tuple[float, bool, AdminSource]] = {}

    def _get_cognito(self) -> Any | None:
        if not self.user_pool_id:
            return None
        if self._cognito_client is None:
            self._cognito_client = boto3.client("cognito-idp", region_name=self._region_name)
        return self._cognito_client

    def invalidate_cache(self, user_id: str | None = None) -> None:
        with self._lock:
            if user_id:
                self._admin_cache.pop(user_id.strip(), None)
                self._identity_cache.pop(user_id.strip(), None)
            else:
                self._admin_cache.clear()
                self._identity_cache.clear()

    @staticmethod
    def _extract_attr(attrs: list[dict[str, Any]] | None, name: str) -> str:
        for item in attrs or []:
            if isinstance(item, dict) and item.get("Name") == name:
                return str(item.get("Value") or "").strip()
        return ""

    def resolve_user_identity(self, user: AuthenticatedUser) -> tuple[str, str]:
        """Resolve ``(email, cognito_username)`` even when the Bearer token is a Cognito access JWT."""
        claims = user.claims or {}
        email = _norm_email(user.email or str(claims.get("email") or ""))
        username = str(claims.get("username") or claims.get("cognito:username") or "").strip()

        if email and username:
            return email, username

        now = time.monotonic()
        with self._lock:
            cached = self._identity_cache.get(user.user_id)
            if cached and now < cached[0]:
                return email or cached[1], username or cached[2]

        cognito = self._get_cognito()
        if cognito is not None and user.user_id and user.user_id != "anonymous":
            try:
                if username:
                    resp = cognito.admin_get_user(
                        UserPoolId=self.user_pool_id,
                        Username=username,
                    )
                    attrs = resp.get("UserAttributes") or []
                    email = email or _norm_email(self._extract_attr(attrs, "email"))
                    username = str(resp.get("Username") or username)
                else:
                    resp = cognito.list_users(
                        UserPoolId=self.user_pool_id,
                        Filter=f'sub = "{user.user_id}"',
                        Limit=1,
                    )
                    users = resp.get("Users") or []
                    if users:
                        attrs = users[0].get("Attributes") or []
                        email = email or _norm_email(self._extract_attr(attrs, "email"))
                        username = str(users[0].get("Username") or "")
            except Exception as exc:
                logger.debug("Cognito identity resolution skipped for %s: %s", user.user_id, exc)

        if self._cache_ttl_s > 0.0 and user.user_id:
            with self._lock:
                self._identity_cache[user.user_id] = (
                    now + max(self._cache_ttl_s, 60.0),
                    email,
                    username,
                )

        if user.user_id and user.user_id != "anonymous":
            self.store.record_user_seen(
                user_id=user.user_id,
                email=email,
                username=username,
            )

        return email, username

    def _check_cognito_admin_group(self, username: str) -> bool:
        cognito = self._get_cognito()
        if cognito is None or not username:
            return False
        try:
            resp = cognito.admin_list_groups_for_user(
                UserPoolId=self.user_pool_id,
                Username=username,
            )
            groups = {
                str(g.get("GroupName") or "").strip().lower()
                for g in (resp.get("Groups") or [])
                if isinstance(g, dict)
            }
            return self.admin_group_name.lower() in groups
        except Exception as exc:
            logger.debug("Cognito admin group check failed for %s: %s", username, exc)
            return False

    def check_admin(self, user: AuthenticatedUser) -> tuple[bool, AdminSource]:
        """Return ``(is_admin, source)`` using fail-closed checks."""
        if not self.enforce_auth:
            return True, "local_dev"

        uid = (user.user_id or "").strip()
        if not uid or uid == "anonymous":
            return False, "none"

        # 1. Fast check: bootstrap user_id env list
        if uid in self.bootstrap_user_ids:
            return True, "bootstrap_env"

        # 2. Fast check: JWT cognito:groups claim (cryptographically signed by Cognito)
        claims = user.claims or {}
        raw_groups = claims.get("cognito:groups")
        if isinstance(raw_groups, list):
            groups_lower = {str(g).strip().lower() for g in raw_groups if str(g).strip()}
            if self.admin_group_name.lower() in groups_lower:
                return True, "cognito_group"

        now = time.monotonic()
        with self._lock:
            cached = self._admin_cache.get(uid)
            if cached and now < cached[0]:
                return cached[1], cached[2]

        email, username = self.resolve_user_identity(user)

        is_admin = False
        source: AdminSource = "none"

        if email and email in self.bootstrap_emails:
            is_admin, source = True, "bootstrap_env"
        elif self.store.get_grant_by_user_id(uid) is not None:
            is_admin, source = True, "role_store"
        elif email and self.store.get_grant_by_email(email) is not None:
            # Bind email pre-grant to concrete user_id for fast O(1) future lookups
            grant = self.store.get_grant_by_email(email)
            if grant is not None and not grant.user_id:
                with contextlib.suppress(Exception):
                    self.store.grant_admin(
                        user_id=uid,
                        email=email,
                        granted_by=grant.granted_by or "email_pregrant",
                    )
            is_admin, source = True, "role_store"
        elif username and self._check_cognito_admin_group(username):
            is_admin, source = True, "cognito_group"

        if self._cache_ttl_s > 0.0:
            with self._lock:
                self._admin_cache[uid] = (now + self._cache_ttl_s, is_admin, source)

        return is_admin, source

    def is_admin(self, user: AuthenticatedUser) -> bool:
        allowed, _ = self.check_admin(user)
        return allowed

    def _list_cognito_users(self) -> tuple[list[dict[str, Any]], set[str]]:
        cognito = self._get_cognito()
        if cognito is None:
            return [], set()

        users: list[dict[str, Any]] = []
        token: str | None = None
        while len(users) < 500:
            kwargs: dict[str, Any] = {"UserPoolId": self.user_pool_id, "Limit": 60}
            if token:
                kwargs["PaginationToken"] = token
            try:
                resp = cognito.list_users(**kwargs)
            except Exception as exc:
                logger.warning("Cognito list_users failed: %s", exc)
                break
            users.extend(resp.get("Users") or [])
            token = resp.get("PaginationToken")
            if not token:
                break

        group_usernames: set[str] = set()
        gtoken: str | None = None
        while len(group_usernames) < 500:
            gkwargs: dict[str, Any] = {
                "UserPoolId": self.user_pool_id,
                "GroupName": self.admin_group_name,
                "Limit": 60,
            }
            if gtoken:
                gkwargs["NextToken"] = gtoken
            try:
                gresp = cognito.list_users_in_group(**gkwargs)
            except Exception as exc:
                logger.debug("Cognito list_users_in_group skipped: %s", exc)
                break
            for item in gresp.get("Users") or []:
                uname = str(item.get("Username") or "").strip()
                if uname:
                    group_usernames.add(uname)
            gtoken = gresp.get("NextToken")
            if not gtoken:
                break

        return users, group_usernames

    def list_users(self, *, current_user_id: str = "") -> list[AdminUserRecord]:
        """Return merged user directory across Cognito User Pool, AdminStore grants, and seen users."""
        grants = self.store.list_grants()
        grant_by_id = {g.user_id: g for g in grants if g.user_id}
        grant_by_email = {_norm_email(g.email): g for g in grants if _norm_email(g.email)}
        seen_users = {u.user_id: u for u in self.store.list_seen_users()}

        records_by_id: dict[str, AdminUserRecord] = {}

        # 1. Authoritative Cognito directory when available
        cognito_users, admin_group_usernames = self._list_cognito_users()
        for raw in cognito_users:
            attrs = raw.get("Attributes") or []
            uid = self._extract_attr(attrs, "sub") or str(raw.get("Username") or "").strip()
            if not uid:
                continue
            email = _norm_email(self._extract_attr(attrs, "email"))
            username = str(raw.get("Username") or "").strip()
            created_dt = raw.get("UserCreateDate")
            created_ms = int(created_dt.timestamp() * 1000) if hasattr(created_dt, "timestamp") else None
            seen_entry = seen_users.get(uid)
            grant = grant_by_id.get(uid) or (grant_by_email.get(email) if email else None)

            is_bootstrap = uid in self.bootstrap_user_ids or (bool(email) and email in self.bootstrap_emails)
            in_group = username in admin_group_usernames
            if is_bootstrap:
                is_admin, source = True, "bootstrap_env"
            elif grant is not None:
                is_admin, source = True, "role_store"
            elif in_group:
                is_admin, source = True, "cognito_group"
            else:
                is_admin, source = False, "none"

            records_by_id[uid] = AdminUserRecord(
                user_id=uid,
                email=email,
                username=username,
                status=str(raw.get("UserStatus") or "CONFIRMED"),
                enabled=bool(raw.get("Enabled", True)),
                is_admin=is_admin,
                admin_source=source,
                granted_by=grant.granted_by if grant else ("environment" if is_bootstrap else ""),
                granted_at_ms=grant.granted_at_ms if grant else None,
                created_at_ms=created_ms,
                last_seen_at_ms=seen_entry.last_seen_at_ms if seen_entry else None,
                can_demote=bool(is_admin and not is_bootstrap and uid != current_user_id),
            )

        # 2. Merge seen users (local dev or users not yet returned by Cognito)
        for uid, entry in seen_users.items():
            if uid in records_by_id:
                continue
            email = _norm_email(entry.email)
            grant = grant_by_id.get(uid) or (grant_by_email.get(email) if email else None)
            is_bootstrap = uid in self.bootstrap_user_ids or (bool(email) and email in self.bootstrap_emails)
            is_admin = bool(is_bootstrap or grant is not None)
            source: AdminSource = (
                "bootstrap_env" if is_bootstrap else ("role_store" if grant is not None else "none")
            )
            records_by_id[uid] = AdminUserRecord(
                user_id=uid,
                email=email,
                username=entry.username or uid,
                status="ACTIVE",
                enabled=True,
                is_admin=is_admin,
                admin_source=source,
                granted_by=grant.granted_by if grant else ("environment" if is_bootstrap else ""),
                granted_at_ms=grant.granted_at_ms if grant else None,
                last_seen_at_ms=entry.last_seen_at_ms,
                can_demote=bool(is_admin and not is_bootstrap and uid != current_user_id),
            )

        # 3. Merge pre-granted email-only admin entries (invited before first sign-up)
        known_emails = {_norm_email(r.email) for r in records_by_id.values() if r.email}
        for grant in grants:
            em = _norm_email(grant.email)
            if grant.user_id and grant.user_id in records_by_id:
                continue
            if em and em in known_emails:
                continue
            synthetic_id = grant.user_id or f"email:{em}"
            records_by_id[synthetic_id] = AdminUserRecord(
                user_id=synthetic_id,
                email=em,
                username=em or synthetic_id,
                status="PRE_AUTHORIZED" if not grant.user_id else "ACTIVE",
                enabled=True,
                is_admin=True,
                admin_source="role_store",
                granted_by=grant.granted_by,
                granted_at_ms=grant.granted_at_ms,
                can_demote=synthetic_id != current_user_id,
            )

        # Prevent demoting the sole remaining admin
        admin_count = sum(1 for r in records_by_id.values() if r.is_admin)
        if admin_count <= 1:
            for rec in records_by_id.values():
                if rec.is_admin:
                    rec.can_demote = False

        out = list(records_by_id.values())
        out.sort(key=lambda r: (not r.is_admin, (r.email or r.user_id).lower()))
        return out

    def promote_user(
        self,
        *,
        target_user_id: str = "",
        target_email: str = "",
        actor: AuthenticatedUser,
    ) -> AdminUserRecord:
        """Upgrade a normal user (or email) to admin immediately and sync Cognito group."""
        uid = (target_user_id or "").strip()
        email = _norm_email(target_email)
        username = ""

        # Resolve target user from directory / Cognito if possible
        existing = self.list_users(current_user_id=actor.user_id)
        match = next(
            (
                u
                for u in existing
                if (uid and u.user_id == uid) or (email and _norm_email(u.email) == email)
            ),
            None,
        )
        if match is not None:
            uid = match.user_id if not match.user_id.startswith("email:") else ""
            email = email or _norm_email(match.email)
            username = match.username

        if not uid and not email:
            raise ValueError("Either user_id or email is required to grant admin access.")

        actor_email, _ = self.resolve_user_identity(actor)
        actor_label = actor_email or actor.user_id
        self.store.grant_admin(user_id=uid, email=email, granted_by=actor_label)

        cognito = self._get_cognito()
        if cognito is not None and username:
            try:
                cognito.admin_add_user_to_group(
                    UserPoolId=self.user_pool_id,
                    Username=username,
                    GroupName=self.admin_group_name,
                )
            except Exception as exc:
                logger.warning("Cognito admin_add_user_to_group failed for %s: %s", username, exc)

        self.invalidate_cache(uid or None)
        refreshed = self.list_users(current_user_id=actor.user_id)
        found = next(
            (
                u
                for u in refreshed
                if (uid and u.user_id == uid) or (email and _norm_email(u.email) == email)
            ),
            None,
        )
        if found is not None:
            return found
        return AdminUserRecord(
            user_id=uid or f"email:{email}",
            email=email,
            username=username or email or uid,
            status="PRE_AUTHORIZED" if not uid else "ACTIVE",
            is_admin=True,
            admin_source="role_store",
            granted_by=actor_label,
            granted_at_ms=int(time.time() * 1000),
        )

    def demote_user(
        self,
        *,
        target_user_id: str,
        actor: AuthenticatedUser,
    ) -> AdminUserRecord | None:
        """Revoke admin privileges from a user (with self-demotion and last-admin guards)."""
        uid = (target_user_id or "").strip()
        if not uid:
            raise ValueError("user_id is required.")
        if uid == actor.user_id:
            raise ValueError("You cannot revoke your own admin access.")

        all_users = self.list_users(current_user_id=actor.user_id)
        target = next((u for u in all_users if u.user_id == uid), None)
        if target is None:
            raise LookupError(f"User '{uid}' not found.")

        if target.admin_source == "bootstrap_env":
            raise ValueError(
                "This admin is configured via environment bootstrap (ADMIN_EMAILS / ADMIN_USER_IDS) "
                "and cannot be revoked from the UI."
            )

        admin_count = sum(1 for u in all_users if u.is_admin)
        if target.is_admin and admin_count <= 1:
            raise ValueError("Cannot revoke the last remaining admin.")

        real_uid = "" if uid.startswith("email:") else uid
        self.store.revoke_admin(user_id=real_uid, email=target.email)

        cognito = self._get_cognito()
        if cognito is not None and target.username and not uid.startswith("email:"):
            try:
                cognito.admin_remove_user_from_group(
                    UserPoolId=self.user_pool_id,
                    Username=target.username,
                    GroupName=self.admin_group_name,
                )
            except Exception as exc:
                logger.warning(
                    "Cognito admin_remove_user_from_group failed for %s: %s",
                    target.username,
                    exc,
                )

        self.invalidate_cache(real_uid or None)
        refreshed = self.list_users(current_user_id=actor.user_id)
        return next((u for u in refreshed if u.user_id == uid), None)


__all__ = [
    "AdminGrantRecord",
    "AdminService",
    "AdminSource",
    "AdminStore",
    "AdminUserRecord",
    "DEFAULT_ADMIN_GROUP_NAME",
    "DynamoDBAdminStore",
    "LocalAdminStore",
    "UserDirectoryEntry",
]
