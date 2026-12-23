"""Lets one save of a paper finish before another save of the same paper checks the library.

The duplicate check looks for a stored paper, but storing one takes many seconds. Two downloads of
the same paper at once would therefore both find nothing and both store it. A claim closes that gap.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)

CLAIMS_PK = "papers/claims"
# Longer than a save takes. A claim left behind by a crash blocks the next save this long at most.
CLAIM_SECONDS = 180
POLL_SECONDS = 1.0


def _is_taken(exc: ClientError) -> bool:
    return exc.response["Error"]["Code"] == "ConditionalCheckFailedException"


class PaperClaims:
    """Short locks in the storage table, one item per identifier of a paper."""

    def __init__(self, client: Any, table_name: str) -> None:
        self._client = client
        self._table = table_name

    @staticmethod
    def _key(identifier: str) -> dict[str, Any]:
        digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()
        return {"pk": {"S": CLAIMS_PK}, "sk": {"S": digest}}

    def _take(self, identifier: str, token: str) -> bool:
        now = time.time()
        try:
            self._client.put_item(
                TableName=self._table,
                Item={
                    **self._key(identifier),
                    "token": {"S": token},
                    "claimed_until": {"N": str(now + CLAIM_SECONDS)},
                },
                ConditionExpression="attribute_not_exists(pk) OR claimed_until < :now",
                ExpressionAttributeValues={":now": {"N": str(now)}},
            )
        except ClientError as exc:
            if _is_taken(exc):
                return False
            raise
        return True

    def _give_back(self, identifier: str, token: str) -> None:
        try:
            self._client.delete_item(
                TableName=self._table,
                Key=self._key(identifier),
                ConditionExpression="#t = :token",
                ExpressionAttributeNames={"#t": "token"},
                ExpressionAttributeValues={":token": {"S": token}},
            )
        except ClientError as exc:
            # Someone else took it over after it ran out.
            if not _is_taken(exc):
                raise

    @asynccontextmanager
    async def hold(self, identifiers: Iterable[str]) -> AsyncIterator[None]:
        """Wait until no other save holds one of ``identifiers``, then hold all of them.

        A failing claim never blocks a save: without it the library works as it did before.
        """
        token = uuid.uuid4().hex
        held: list[str] = []
        waited = False
        try:
            # Everyone takes them in the same order, so two saves cannot wait for each other.
            for identifier in sorted({i for i in identifiers if i}):
                while not await asyncio.to_thread(self._take, identifier, token):
                    waited = True
                    await asyncio.sleep(POLL_SECONDS)
                held.append(identifier)
        except (BotoCoreError, ClientError):
            logger.warning("Saving without a claim, so a duplicate is possible", exc_info=True)
        except BaseException:
            await self._release(held, token)
            raise
        try:
            if waited:
                # The library is read with eventual consistency; let the other save show up.
                await asyncio.sleep(POLL_SECONDS)
            yield
        finally:
            await self._release(held, token)

    async def _release(self, held: list[str], token: str) -> None:
        for identifier in held:
            try:
                await asyncio.to_thread(self._give_back, identifier, token)
            except (BotoCoreError, ClientError):
                logger.warning("A paper claim was not released; it runs out by itself")
