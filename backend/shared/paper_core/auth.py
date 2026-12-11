"""Production Cognito JWT (RS256 JWKS) verification and origin verification for Edge BFF."""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass
from typing import Any

import jwt
from fastapi import HTTPException
from jwt import PyJWKClient

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class AuthenticatedUser:
    """Verified identity extracted from the incoming Bearer JWT."""

    user_id: str
    email: str = ""
    claims: dict[str, Any] | None = None


class CognitoJwtVerifier:
    """Validates Cognito RS256 access/ID JWTs against the User Pool JWKS endpoint.

    - When ``user_pool_id`` is configured (production/staging AWS), cryptographically verifies
      signature, expiration (``exp``), issuer (``iss``), and optional ``client_id`` / ``aud``.
    - When ``user_pool_id`` is empty (local dev / unit tests), enforces presence of a non-empty
      Bearer token when ``enforce_auth=True`` and safely extracts ``sub`` if the token is a JWT.
    """

    def __init__(
        self,
        *,
        region: str,
        user_pool_id: str = "",
        client_id: str = "",
        enforce_auth: bool = True,
        jwk_client: Any | None = None,
    ) -> None:
        self.region = region
        self.user_pool_id = user_pool_id.strip()
        self.client_id = client_id.strip()
        self.enforce_auth = enforce_auth
        self._issuer = (
            f"https://cognito-idp.{self.region}.amazonaws.com/{self.user_pool_id}"
            if self.user_pool_id
            else ""
        )
        self._jwk_client = jwk_client

    @property
    def verifies_cryptographically(self) -> bool:
        return bool(self.user_pool_id)

    def _get_jwk_client(self) -> Any:
        if self._jwk_client is None:
            jwks_url = f"{self._issuer}/.well-known/jwks.json"
            self._jwk_client = PyJWKClient(jwks_url, cache_keys=True, lifespan=3600)
        return self._jwk_client

    def authenticate(self, authorization: str | None) -> AuthenticatedUser:
        if not authorization or not authorization.startswith("Bearer "):
            if self.enforce_auth:
                raise HTTPException(status_code=401, detail="Missing Bearer access token.")
            return AuthenticatedUser(user_id="anonymous")

        token = authorization[len("Bearer ") :].strip()
        if not token:
            if self.enforce_auth:
                raise HTTPException(status_code=401, detail="Empty Bearer access token.")
            return AuthenticatedUser(user_id="anonymous")

        if self.user_pool_id:
            try:
                signing_key = self._get_jwk_client().get_signing_key_from_jwt(token)
                claims = jwt.decode(
                    token,
                    signing_key.key,
                    algorithms=["RS256"],
                    issuer=self._issuer,
                    options={"verify_aud": False},
                )
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("Cognito JWT verification failed: %s", exc)
                raise HTTPException(
                    status_code=401, detail="Invalid or expired Cognito access token."
                ) from exc

            token_use = str(claims.get("token_use") or "")
            if token_use and token_use not in {"access", "id"}:
                raise HTTPException(status_code=401, detail="Unsupported Cognito token_use.")

            if self.client_id:
                token_client = str(claims.get("client_id") or claims.get("aud") or "")
                if token_client != self.client_id:
                    raise HTTPException(
                        status_code=401, detail="Token client_id does not match this application."
                    )

            sub = str(claims.get("sub") or "").strip()
            if not sub:
                raise HTTPException(status_code=401, detail="Token missing 'sub' claim.")
            return AuthenticatedUser(
                user_id=sub,
                email=str(claims.get("email") or ""),
                claims=dict(claims),
            )

        # Local dev / test fallback (no Cognito User Pool configured): try unverified sub extraction.
        try:
            unverified = jwt.decode(token, options={"verify_signature": False})
            if isinstance(unverified, dict) and unverified.get("sub"):
                return AuthenticatedUser(
                    user_id=str(unverified["sub"]),
                    email=str(unverified.get("email") or ""),
                    claims=unverified,
                )
        except Exception:
            pass
        return AuthenticatedUser(user_id="anonymous")


def verify_origin_secret(header_value: str | None, expected_secret: str) -> None:
    """Enforce CloudFront-to-ALB shared secret header when configured."""
    expected = expected_secret.strip()
    if not expected:
        return
    if not header_value or not secrets.compare_digest(header_value.strip(), expected):
        raise HTTPException(status_code=403, detail="Forbidden origin request.")


__all__ = ["AuthenticatedUser", "CognitoJwtVerifier", "verify_origin_secret"]
