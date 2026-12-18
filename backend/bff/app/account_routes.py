"""User-scoped account data management routes for the Edge BFF.

Provides self-service cleanup of private per-user application data (chats and
feed interest profiles) prior to permanent Amazon Cognito account deletion.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Header
from paper_core.auth import AuthenticatedUser
from paper_core.chats import ChatStore
from paper_core.feed import InterestStore


def register_account_routes(
    app: FastAPI,
    *,
    authenticate: Callable[[str | None, str | None], AuthenticatedUser],
    chats: ChatStore,
    interests: InterestStore,
) -> None:
    """Register strictly user-scoped account data endpoints on the BFF FastAPI app."""

    @app.delete("/api/account/data")
    @app.delete("/account/data")
    def delete_account_data(
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Delete the signed-in user's private chat history and interest profile."""
        user = authenticate(authorization, x_origin_verify)
        deleted_chats = chats.delete_all_chats(user.user_id)
        deleted_interests = interests.delete_profile(user.user_id)
        return {
            "deleted": True,
            "deleted_chats": deleted_chats,
            "deleted_interests": deleted_interests,
        }
