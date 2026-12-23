"""Local / offline AWS client adapters for running strands-dynamodb-storage in dev and tests.

Isolated from production DynamoDBPaperStore logic so test/offline simulators do not clutter
the production storage module.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import threading
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError


def _serialize_ddb_attr(attr: dict[str, Any]) -> dict[str, Any]:
    if "B" in attr:
        raw = attr["B"]
        data = bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else str(raw).encode("utf-8")
        return {"B_b64": base64.b64encode(data).decode("ascii")}
    if "M" in attr:
        return {"M": {k: _serialize_ddb_attr(v) for k, v in attr["M"].items()}}
    if "L" in attr:
        return {"L": [_serialize_ddb_attr(v) for v in attr["L"]]}
    return dict(attr)


def _deserialize_ddb_attr(attr: dict[str, Any]) -> dict[str, Any]:
    if "B_b64" in attr:
        return {"B": base64.b64decode(attr["B_b64"])}
    if "M" in attr:
        return {"M": {k: _deserialize_ddb_attr(v) for k, v in attr["M"].items()}}
    if "L" in attr:
        return {"L": [_deserialize_ddb_attr(v) for v in attr["L"]]}
    return dict(attr)


def _unmarshal_meta(attr: dict[str, Any] | None) -> dict[str, Any] | None:
    if attr is None or "M" not in attr:
        return None
    out: dict[str, Any] = {}
    for key, value in attr["M"].items():
        if "BOOL" in value:
            out[key] = value["BOOL"]
        elif "N" in value:
            raw = value["N"]
            num = float(raw)
            out[key] = int(num) if num.is_integer() and "." not in raw and "e" not in raw.lower() else num
        else:
            out[key] = value.get("S")
    return out


def _condition_failed(operation: str) -> ClientError:
    return ClientError({"Error": {"Code": "ConditionalCheckFailedException"}}, operation)


class LocalDynamoDBClient:
    """Low-level boto3 DynamoDB client stand-in (pk/sk + optional disk persistence)."""

    def __init__(self, persist_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._tables: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        self._persist_path = persist_path
        if self._persist_path is not None and self._persist_path.exists():
            self._load_from_disk()

    def _load_from_disk(self) -> None:
        assert self._persist_path is not None
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        for table_name, rows in raw.items():
            table: dict[tuple[str, str], dict[str, Any]] = {}
            for row in rows:
                item = {k: _deserialize_ddb_attr(v) for k, v in row.items()}
                table[(item["pk"]["S"], item["sk"]["S"])] = item
            self._tables[table_name] = table

    def _flush_to_disk(self) -> None:
        if self._persist_path is None:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = {
            table_name: [
                {k: _serialize_ddb_attr(v) for k, v in item.items()}
                for item in table.values()
            ]
            for table_name, table in self._tables.items()
        }
        tmp = self._persist_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(serialized), encoding="utf-8")
        tmp.replace(self._persist_path)

    def put_item(
        self,
        *,
        TableName: str,
        Item: dict[str, Any],
        ReturnValues: str | None = None,
        ConditionExpression: str | None = None,
        ExpressionAttributeValues: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        with self._lock:
            table = self._tables.setdefault(TableName, {})
            key = (Item["pk"]["S"], Item["sk"]["S"])
            old = table.get(key)
            if ConditionExpression is not None:
                # The one condition in use: free, or held by someone whose time ran out.
                assert ConditionExpression == "attribute_not_exists(pk) OR claimed_until < :now"
                now = float((ExpressionAttributeValues or {})[":now"]["N"])
                if old is not None and float(old["claimed_until"]["N"]) >= now:
                    raise _condition_failed("PutItem")
            table[key] = dict(Item)
            self._flush_to_disk()
            if ReturnValues == "ALL_OLD" and old is not None:
                return {"Attributes": dict(old)}
            return {}

    def get_item(self, *, TableName: str, Key: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        with self._lock:
            item = self._tables.get(TableName, {}).get((Key["pk"]["S"], Key["sk"]["S"]))
            return {"Item": dict(item)} if item is not None else {}

    def delete_item(
        self,
        *,
        TableName: str,
        Key: dict[str, Any],
        ReturnValues: str | None = None,
        ConditionExpression: str | None = None,
        ExpressionAttributeValues: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        with self._lock:
            if ConditionExpression is not None:
                assert ConditionExpression == "#t = :token"
                now_held = self._tables.get(TableName, {}).get((Key["pk"]["S"], Key["sk"]["S"]), {})
                if now_held.get("token") != (ExpressionAttributeValues or {})[":token"]:
                    raise _condition_failed("DeleteItem")
            old = self._tables.get(TableName, {}).pop((Key["pk"]["S"], Key["sk"]["S"]), None)
            self._flush_to_disk()
            if ReturnValues == "ALL_OLD" and old is not None:
                return {"Attributes": dict(old)}
            return {}

    def query(
        self,
        *,
        TableName: str,
        KeyConditionExpression: str,
        ExpressionAttributeNames: dict[str, str],
        ExpressionAttributeValues: dict[str, Any],
        FilterExpression: str | None = None,
        Limit: int | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        with self._lock:
            table = self._tables.get(TableName, {})
            target_pk = ExpressionAttributeValues[":pk"]["S"]
            sk_prefix = (
                ExpressionAttributeValues[":sk"]["S"]
                if "begins_with" in KeyConditionExpression and ":sk" in ExpressionAttributeValues
                else None
            )
            sk_between = (
                (ExpressionAttributeValues[":from"]["S"], ExpressionAttributeValues[":to"]["S"])
                if "BETWEEN" in KeyConditionExpression
                else None
            )
            now_val = (
                float(ExpressionAttributeValues[":now"]["N"])
                if FilterExpression and ":now" in ExpressionAttributeValues
                else None
            )
            ttl_attr = ExpressionAttributeNames.get("#ttl")

            matched: list[tuple[str, dict[str, Any]]] = []
            for (pk, sk), item in table.items():
                if pk != target_pk:
                    continue
                if sk_prefix is not None and not sk.startswith(sk_prefix):
                    continue
                if sk_between is not None and not (sk_between[0] <= sk <= sk_between[1]):
                    continue
                if now_val is not None and ttl_attr and ttl_attr in item:
                    try:
                        if float(item[ttl_attr]["N"]) <= now_val:
                            continue
                    except (KeyError, TypeError, ValueError):
                        pass
                matched.append((sk, dict(item)))

            matched.sort(key=lambda pair: pair[0])
            items = [item for _, item in matched]
            if Limit is not None:
                items = items[:Limit]
            return {"Items": items}

    def all_items(self, table_name: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._tables.get(table_name, {}).values()]


class LocalS3Client:
    """Low-level boto3 S3 client stand-in (optional disk persistence)."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._root = root_dir
        self._objects: dict[tuple[str, str], bytes] = {}
        if self._root is not None:
            self._root.mkdir(parents=True, exist_ok=True)

    def _blob_path(self, bucket: str, key: str) -> Path:
        assert self._root is not None
        digest = hashlib.sha256(f"{bucket}/{key}".encode()).hexdigest()
        return self._root / f"{digest}.bin"

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kwargs: Any) -> dict[str, Any]:
        raw = bytes(Body) if isinstance(Body, (bytes, bytearray, memoryview)) else str(Body).encode("utf-8")
        with self._lock:
            if self._root is not None:
                self._blob_path(Bucket, Key).write_bytes(raw)
            else:
                self._objects[(Bucket, Key)] = raw
        return {}

    def get_object(self, *, Bucket: str, Key: str, **_kwargs: Any) -> dict[str, Any]:
        with self._lock:
            if self._root is not None:
                path = self._blob_path(Bucket, Key)
                if not path.exists():
                    raise KeyError(f"s3://{Bucket}/{Key} not found")
                data = path.read_bytes()
            else:
                if (Bucket, Key) not in self._objects:
                    raise KeyError(f"s3://{Bucket}/{Key} not found")
                data = self._objects[(Bucket, Key)]
        return {"Body": io.BytesIO(data)}

    def delete_object(self, *, Bucket: str, Key: str, **_kwargs: Any) -> dict[str, Any]:
        with self._lock:
            if self._root is not None:
                self._blob_path(Bucket, Key).unlink(missing_ok=True)
            else:
                self._objects.pop((Bucket, Key), None)
        return {}


def _cosine_distance(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 2.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return 1.0 - (dot / (na * nb))


def make_local_vector_search_adapter(ddb_client: LocalDynamoDBClient, ttl_attribute: str = "expireAt"):
    """Create a ``VectorSearchAdapter`` executing exact COSINE distance over ``LocalDynamoDBClient``."""

    async def _search(params: dict[str, Any]) -> list[dict[str, Any]]:
        table_name = str(params["table_name"])
        vector_attr = str(params.get("vector_attribute") or "vector")
        query_vec = [float(x) for x in params["vector"]]
        top_k = int(params["top_k"])
        target_pk = params.get("pk")
        meta_filter = params.get("filter")

        scored: list[tuple[float, dict[str, Any]]] = []
        for item in ddb_client.all_items(table_name):
            if target_pk is not None and item.get("pk", {}).get("S") != target_pk:
                continue
            raw_vec = item.get(vector_attr, {}).get("L")
            if not raw_vec:
                continue
            item_vec = [float(elem["N"]) for elem in raw_vec if "N" in elem]
            if len(item_vec) != len(query_vec):
                continue
            meta = _unmarshal_meta(item.get("meta"))
            if isinstance(meta_filter, dict) and (
                meta is None or not all(meta.get(k) == v for k, v in meta_filter.items())
            ):
                continue
            dist = _cosine_distance(query_vec, item_vec)
            match: dict[str, Any] = {
                "key": item["k"]["S"],
                "score": dist,
            }
            if meta is not None:
                match["metadata"] = meta
            if ttl_attribute in item and "N" in item[ttl_attribute]:
                match["expire_at"] = float(item[ttl_attribute]["N"])
            scored.append((dist, match))

        scored.sort(key=lambda pair: pair[0])
        return [match for _, match in scored[:top_k]]

    return _search
