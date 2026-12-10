"""Paper storage & semantic retrieval backed exclusively by aws/strands-dynamodb-storage.

Architecture:
- One shared ``DynamoDBStorage`` table (lowercase ``pk`` / ``sk`` + ``vector_index`` + S3 offload)
  serves:
  1. Paper catalog metadata, parsed documents, and raw PDF/image bytes under ``papers/catalog/``
     (values >380 KB automatically offload to S3 via ``DynamoDBStorage(s3_bucket=...)``).
  2. Semantic vector search via ``DynamoDBMemoryStore`` under ``library/papers/`` (dedicated
     partition ``pk = "library/papers"``), wired directly into Strands ``MemoryManager``.
  3. Agent session snapshots under ``session/<id>/`` via ``SnapshotSessionManager``.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import hashlib
import io
import json
import math
import threading
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from strands.memory import (
    MemoryEntry,
    MemoryInjectionConfig,
    MemoryManager,
    MemoryStore,
    MemoryToolConfig,
    SearchOptions,
)
from strands_dynamodb_storage import DynamoDBMemoryStore, DynamoDBStorage, Embedder

from paper_core.embedder import DEFAULT_NEMOTRON_DIMENSIONS, LocalHashEmbedder
from paper_core.models import PaperAnalysis, PaperDocument, PaperMetadata
from paper_core.store import PaperStore

PAPERS_CATALOG_NAMESPACE = "papers/catalog"
PAPERS_MEMORY_NAMESPACE = "library/papers"
PAPERS_MEMORY_STORE_NAME = "papers"
MAX_TEXT_CHUNKS_PER_PAPER = 16
TEXT_CHUNK_CHARS = 3200


def _run_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    """Safely execute a coroutine from synchronous code, even if an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# Local / offline AWS client adapters so strands-dynamodb-storage runs for real
# in local development and automated unit tests (zero dual storage code paths).
# ---------------------------------------------------------------------------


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


class LocalDynamoDBClient:
    """Low-level boto3 DynamoDB client stand-in (pk/sk + optional disk persistence) for DynamoDBStorage."""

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
        **_kwargs: Any,
    ) -> dict[str, Any]:
        with self._lock:
            table = self._tables.setdefault(TableName, {})
            key = (Item["pk"]["S"], Item["sk"]["S"])
            old = table.get(key)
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
        **_kwargs: Any,
    ) -> dict[str, Any]:
        with self._lock:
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
    """Low-level boto3 S3 client stand-in (optional disk persistence) for DynamoDBStorage S3 offload."""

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


# ---------------------------------------------------------------------------
# Scoped DynamoDBMemoryStore wrapper (preserves UI paper_ids scoping while still
# retrieving exclusively through DynamoDBMemoryStore vector search)
# ---------------------------------------------------------------------------


class ScopedDynamoDBMemoryStore(MemoryStore):
    """Read-only view of ``DynamoDBMemoryStore`` with optional paper scoping and reranking."""

    def __init__(
        self,
        inner: DynamoDBMemoryStore,
        *,
        allowed_paper_ids: list[str] | None = None,
        max_search_results: int = 5,
        reranker: Any | None = None,
        rerank_candidates: int = 20,
    ) -> None:
        self.name = inner.name
        self.description = inner.description
        self.max_search_results = max_search_results
        self.writable = False
        self.extraction = None
        self._inner = inner
        self._allowed = set(allowed_paper_ids) if allowed_paper_ids else None
        self._reranker = reranker
        self._rerank_candidates = max(1, int(rerank_candidates))

    async def search(self, query: str, options: SearchOptions | None = None) -> list[MemoryEntry]:
        requested = int((options or {}).get("max_search_results") or self.max_search_results or 5)
        if self._allowed is None and self._reranker is None:
            return await self._inner.search(query, {"max_search_results": requested})

        base_target = max(requested, self._rerank_candidates) if self._reranker is not None else requested
        overfetch = min(100, max(base_target * 5, 25)) if self._allowed is not None else min(100, base_target)
        entries = await self._inner.search(query, {"max_search_results": overfetch})
        if self._allowed is not None:
            entries = [
                entry
                for entry in entries
                if (entry.metadata or {}).get("paper_id") in self._allowed
            ]

        if self._reranker is not None and len(entries) > 1:
            candidates = entries[: max(requested, self._rerank_candidates)]
            ranked = await self._reranker.rerank(
                query,
                [entry.content for entry in candidates],
                top_n=requested,
            )
            reranked_entries: list[MemoryEntry] = []
            for idx, score in ranked:
                if 0 <= idx < len(candidates):
                    entry = candidates[idx]
                    meta = dict(entry.metadata or {})
                    meta["_rerank_score"] = score
                    reranked_entries.append(
                        MemoryEntry(
                            content=entry.content,
                            store_name=entry.store_name,
                            metadata=meta,
                        )
                    )
            if reranked_entries:
                return reranked_entries[:requested]

        return entries[:requested]


# ---------------------------------------------------------------------------
# PaperStore backed 100% by strands-dynamodb-storage
# ---------------------------------------------------------------------------


def _build_paper_profile_text(doc: PaperDocument) -> str:
    """Build the semantic retrieval profile text indexed into DynamoDBMemoryStore."""
    meta = doc.metadata
    analysis = meta.analysis
    lines = [
        f"Paper ID: {meta.paper_id}",
        f"Title: {meta.title}",
        f"Source: {meta.source_type} ({meta.source_ref})",
        f"Pages: {meta.page_count} | Format: {meta.content_type}",
    ]
    if analysis:
        if analysis.authors:
            lines.append(f"Authors: {', '.join(analysis.authors)}")
        if analysis.study_type:
            lines.append(f"Study Type: {analysis.study_type}")
        if analysis.sample_size:
            lines.append(f"Sample Size: {analysis.sample_size}")
        if analysis.topics:
            lines.append(f"Topics: {', '.join(analysis.topics)}")
        if analysis.summary:
            lines.append(f"Summary: {analysis.summary}")
        if analysis.main_approach:
            lines.append(f"Main Approach: {analysis.main_approach}")
        if analysis.key_findings:
            lines.append("Key Findings:\n- " + "\n- ".join(analysis.key_findings))
        if analysis.limitations:
            lines.append("Limitations:\n- " + "\n- ".join(analysis.limitations))
        if analysis.sections:
            lines.append(f"Sections: {', '.join(analysis.sections)}")
    elif doc.pages:
        excerpt = doc.full_text[:3000].strip()
        if excerpt:
            lines.append(f"Excerpt:\n{excerpt}")
    return "\n".join(lines)


def _chunk_document_text(doc: PaperDocument) -> list[tuple[int, str]]:
    """Split extracted text pages into bounded passages for semantic indexing."""
    chunks: list[tuple[int, str]] = []
    for page in doc.pages:
        text = page.text.strip()
        if not text:
            continue
        start = 0
        while start < len(text) and len(chunks) < MAX_TEXT_CHUNKS_PER_PAPER:
            segment = text[start : start + TEXT_CHUNK_CHARS].strip()
            if segment:
                chunks.append((page.page_number, segment))
            start += TEXT_CHUNK_CHARS
        if len(chunks) >= MAX_TEXT_CHUNKS_PER_PAPER:
            break
    return chunks


class DynamoDBPaperStore(PaperStore):
    """Unified PaperStore backed exclusively by ``strands-dynamodb-storage``.

    - ``DynamoDBStorage`` (with S3 offload for payloads >380 KB) stores paper metadata,
      parsed documents, and raw PDF/image bytes under namespace ``papers/catalog/``.
    - ``DynamoDBMemoryStore`` indexes every paper's searchable profile, text chunks,
      and (when supported by the embedder, e.g. Nemotron-3.5-Embed-1B-BF16) multimodal
      document images under namespace ``library/papers/`` for vector search.
    - The same ``base_storage`` instance also backs Strands ``SnapshotSessionManager``.
    """

    def __init__(
        self,
        *,
        storage: DynamoDBStorage,
        embedder: Embedder | Any,
        reranker: Any | None = None,
        rerank_candidates: int = 20,
        s3_bucket: str = "",
        region_name: str = "us-east-1",
        staging_s3_client: Any | None = None,
        default_search_results: int = 5,
    ) -> None:
        self.base_storage: DynamoDBStorage = storage
        self.catalog_storage: DynamoDBStorage = storage.namespace(PAPERS_CATALOG_NAMESPACE)
        self.memory_storage: DynamoDBStorage = storage.namespace(PAPERS_MEMORY_NAMESPACE)
        self.embedder = embedder
        self.reranker = reranker
        self._rerank_candidates = max(1, int(rerank_candidates))
        self.memory_store: DynamoDBMemoryStore = DynamoDBMemoryStore(
            self.memory_storage,
            embedder=embedder,
            name=PAPERS_MEMORY_STORE_NAME,
            description=(
                "Semantic research paper library stored in Amazon DynamoDB vector storage. "
                "Each entry contains a paper's paper_id, title, summary, key findings, "
                "study design, sample size, and passages."
            ),
            max_search_results=default_search_results,
            writable=False,
        )
        self._s3_bucket = s3_bucket.strip()
        self._region_name = region_name
        self._staging_s3 = staging_s3_client
        self._default_search_results = default_search_results

    def build_memory_manager(
        self,
        *,
        allowed_paper_ids: list[str] | None = None,
        max_search_results: int | None = None,
        enable_injection: bool = True,
    ) -> MemoryManager:
        """Build the Strands ``MemoryManager`` that is the agent's ONLY paper discovery path."""
        top_k = max_search_results or self._default_search_results
        store: MemoryStore = ScopedDynamoDBMemoryStore(
            self.memory_store,
            allowed_paper_ids=allowed_paper_ids,
            max_search_results=top_k,
            reranker=self.reranker,
            rerank_candidates=self._rerank_candidates,
        )
        return MemoryManager(
            stores=[store],
            search_tool_config=MemoryToolConfig(
                name="search_papers",
                description=(
                    "Semantically search the research paper library stored in Amazon DynamoDB "
                    "vector storage. Returns matching paper profiles and passages with their "
                    "`paper_id`, `title`, summary, key findings, and study metadata. Use the "
                    "returned `paper_id` with `read_paper(paper_id)` to open the full raw PDF "
                    "or image directly from DynamoDBStorage."
                ),
            ),
            add_tool_config=False,
            injection=(MemoryInjectionConfig(max_entries=top_k) if enable_injection else False),
        )

    @staticmethod
    def _meta_key(paper_id: str) -> str:
        return f"meta/{paper_id}.json"

    @staticmethod
    def _doc_key(paper_id: str) -> str:
        return f"doc/{paper_id}.json"

    @staticmethod
    def _raw_key(paper_id: str) -> str:
        return f"raw/{paper_id}"

    @staticmethod
    def _memkeys_key(paper_id: str) -> str:
        return f"memkeys/{paper_id}.json"

    async def _delete_paper_memories(self, paper_id: str) -> None:
        raw_keys = await self.catalog_storage.read(self._memkeys_key(paper_id))
        if not raw_keys:
            return
        try:
            keys = json.loads(raw_keys.decode("utf-8"))
        except Exception:
            keys = []
        if isinstance(keys, list):
            for key in keys:
                if isinstance(key, str) and key:
                    with contextlib.suppress(Exception):
                        await self.memory_storage.delete(key)
        with contextlib.suppress(Exception):
            await self.catalog_storage.delete(self._memkeys_key(paper_id))

    async def _index_paper_vectors(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
    ) -> list[str]:
        """Embed and index a paper into DynamoDBMemoryStore (and multimodal vector if image)."""
        meta = document.metadata
        await self._delete_paper_memories(meta.paper_id)

        base_meta: dict[str, Any] = {
            "paper_id": meta.paper_id,
            "title": meta.title,
            "source_type": meta.source_type,
            "content_type": meta.content_type,
            "page_count": meta.page_count,
            "has_raw_pdf": meta.has_raw_pdf,
            "has_raw_image": meta.has_raw_image,
        }

        written_keys: list[str] = []
        profile_text = _build_paper_profile_text(document)

        # If the paper is an uploaded scientific figure/page image and the embedder supports
        # native multimodal image+text embedding (Nemotron-3.5-Embed-1B-BF16), index its
        # visual+text vector directly in the same DynamoDBMemoryStore key prefix!
        multimodal_fn = getattr(self.embedder, "embed_multimodal", None)
        if meta.has_raw_image and raw_bytes and callable(multimodal_fn):
            vector = await multimodal_fn(
                text=profile_text,
                image_bytes=raw_bytes,
                image_mime_type=meta.content_type,
                purpose="document",
            )
            payload = profile_text.encode("utf-8")
            key = f"memory/{self.memory_store.name}/{hashlib.sha256(payload).hexdigest()[:32]}"
            await self.memory_storage.write(
                key,
                payload,
                vector=vector,
                metadata={**base_meta, "chunk_type": "multimodal_profile"},
            )
            written_keys.append(key)
        else:
            profile_key = await self.memory_store.add(
                profile_text,
                {**base_meta, "chunk_type": "profile"},
            )
            written_keys.append(profile_key)

        for idx, (page_num, chunk_text) in enumerate(_chunk_document_text(document)):
            passage = f"Paper ID: {meta.paper_id} | Title: {meta.title} | Page {page_num}\n{chunk_text}"
            chunk_key = await self.memory_store.add(
                passage,
                {
                    **base_meta,
                    "chunk_type": "page",
                    "page_number": page_num,
                    "chunk_index": idx,
                },
            )
            if chunk_key not in written_keys:
                written_keys.append(chunk_key)

        await self.catalog_storage.write(
            self._memkeys_key(meta.paper_id),
            json.dumps(written_keys).encode("utf-8"),
        )
        return written_keys

    async def asave(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
        raw_filename: str | None = None,
    ) -> PaperDocument:
        meta = document.metadata
        meta.document_storage_key = f"{PAPERS_CATALOG_NAMESPACE}/{self._doc_key(meta.paper_id)}"

        if raw_bytes is not None:
            await self.catalog_storage.write(self._raw_key(meta.paper_id), raw_bytes)
            safe_suffix = Path(raw_filename).name if raw_filename else meta.paper_id
            meta.raw_storage_key = f"{PAPERS_CATALOG_NAMESPACE}/{self._raw_key(meta.paper_id)}/{safe_suffix}"

        await self.catalog_storage.write(
            self._doc_key(meta.paper_id),
            document.model_dump_json().encode("utf-8"),
        )
        await self.catalog_storage.write(
            self._meta_key(meta.paper_id),
            meta.model_dump_json().encode("utf-8"),
        )
        await self._index_paper_vectors(document, raw_bytes=raw_bytes)
        return document

    async def aget(self, paper_id: str) -> PaperDocument | None:
        raw = await self.catalog_storage.read(self._doc_key(paper_id))
        if raw is None:
            return None
        return PaperDocument.model_validate_json(raw.decode("utf-8"))

    async def aget_raw_bytes(self, paper_id: str) -> bytes | None:
        return await self.catalog_storage.read(self._raw_key(paper_id))

    async def alist_papers(self) -> list[PaperMetadata]:
        keys = await self.catalog_storage.list("meta/")
        if not keys:
            return []
        payloads = await asyncio.gather(*(self.catalog_storage.read(key) for key in keys))
        items: list[PaperMetadata] = []
        for raw in payloads:
            if raw is not None:
                items.append(PaperMetadata.model_validate_json(raw.decode("utf-8")))
        items.sort(key=lambda m: m.created_at_ms, reverse=True)
        return items

    async def aupdate_analysis(self, paper_id: str, analysis: PaperAnalysis) -> PaperDocument | None:
        doc = await self.aget(paper_id)
        if doc is None:
            return None
        doc.metadata.analysis = analysis
        if analysis.title and analysis.title.strip():
            doc.metadata.title = analysis.title.strip()
        doc.metadata.status = "processed"
        raw_bytes = await self.aget_raw_bytes(paper_id) if doc.metadata.has_raw_image else None
        await self.catalog_storage.write(
            self._doc_key(paper_id),
            doc.model_dump_json().encode("utf-8"),
        )
        await self.catalog_storage.write(
            self._meta_key(paper_id),
            doc.metadata.model_dump_json().encode("utf-8"),
        )
        await self._index_paper_vectors(doc, raw_bytes=raw_bytes)
        return doc

    async def adelete(self, paper_id: str) -> bool:
        existing = await self.catalog_storage.read(self._meta_key(paper_id))
        if existing is None:
            return False
        await self._delete_paper_memories(paper_id)
        await self.catalog_storage.delete(self._meta_key(paper_id))
        await self.catalog_storage.delete(self._doc_key(paper_id))
        with contextlib.suppress(Exception):
            await self.catalog_storage.delete(self._raw_key(paper_id))
        return True

    async def asearch_memory(
        self,
        query: str,
        *,
        max_search_results: int | None = None,
        allowed_paper_ids: list[str] | None = None,
    ) -> list[MemoryEntry]:
        store: MemoryStore = ScopedDynamoDBMemoryStore(
            self.memory_store,
            allowed_paper_ids=allowed_paper_ids,
            max_search_results=max_search_results or self._default_search_results,
            reranker=self.reranker,
            rerank_candidates=self._rerank_candidates,
        )
        return await store.search(
            query,
            {"max_search_results": max_search_results or self._default_search_results},
        )

    async def asearch_papers(self, query: str, *, max_results: int = 10) -> list[dict[str, Any]]:
        """Search papers for UI/BFF using DynamoDBMemoryStore semantic search (plus empty-query list)."""
        cleaned = query.strip()
        papers = await self.alist_papers()
        if not cleaned:
            return [{"paper": p.model_dump(), "match_field": "", "snippet": ""} for p in papers]

        by_id = {p.paper_id: p for p in papers}
        entries = await self.asearch_memory(cleaned, max_search_results=max_results)
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for entry in entries:
            meta_map = entry.metadata or {}
            pid = str(meta_map.get("paper_id") or "")
            paper = by_id.get(pid)
            if paper is None or pid in seen_ids:
                continue
            seen_ids.add(pid)
            snippet = " ".join(entry.content.split())[:220]
            if len(entry.content) > 220:
                snippet += "..."
            results.append(
                {
                    "paper": paper.model_dump(),
                    "match_field": str(meta_map.get("chunk_type") or "semantic_vector"),
                    "snippet": snippet,
                    "score": (
                        meta_map.get("_rerank_score")
                        if meta_map.get("_rerank_score") is not None
                        else meta_map.get("_score")
                    ),
                }
            )
        return results

    # --- Sync PaperStore contract wrappers ---

    def save(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
        raw_filename: str | None = None,
    ) -> PaperDocument:
        return _run_sync(
            self.asave(document, raw_bytes=raw_bytes, raw_filename=raw_filename)
        )

    def get(self, paper_id: str) -> PaperDocument | None:
        return _run_sync(self.aget(paper_id))

    def get_raw_bytes(self, paper_id: str) -> bytes | None:
        return _run_sync(self.aget_raw_bytes(paper_id))

    def list_papers(self) -> list[PaperMetadata]:
        return _run_sync(self.alist_papers())

    def update_analysis(self, paper_id: str, analysis: PaperAnalysis) -> PaperDocument | None:
        return _run_sync(self.aupdate_analysis(paper_id, analysis))

    def delete(self, paper_id: str) -> bool:
        return _run_sync(self.adelete(paper_id))

    def search_papers(self, query: str) -> list[dict[str, Any]]:
        return _run_sync(self.asearch_papers(query))

    # --- Presigned browser upload staging helpers (strictly for ingestion staging, never retrieval) ---

    @property
    def supports_staged_s3_upload(self) -> bool:
        return bool(self._s3_bucket)

    def _get_staging_s3(self) -> Any:
        if not self._s3_bucket:
            raise ValueError("PAPERS_S3_BUCKET is required for staged S3 uploads.")
        if self._staging_s3 is None:
            self._staging_s3 = boto3.client(
                "s3",
                region_name=self._region_name,
                endpoint_url=f"https://s3.{self._region_name}.amazonaws.com",
                config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "virtual"}),
            )
        return self._staging_s3

    def create_presigned_upload_url(
        self,
        *,
        s3_key: str,
        content_type: str = "application/pdf",
        expires_in: int = 900,
    ) -> str:
        return str(
            self._get_staging_s3().generate_presigned_url(
                ClientMethod="put_object",
                Params={
                    "Bucket": self._s3_bucket,
                    "Key": s3_key,
                    "ContentType": content_type,
                },
                ExpiresIn=expires_in,
            )
        )

    def get_staged_bytes(self, s3_key: str) -> bytes:
        obj = self._get_staging_s3().get_object(Bucket=self._s3_bucket, Key=s3_key)
        data = obj["Body"].read()
        return data if isinstance(data, bytes) else bytes(data)

    def delete_staged_object(self, s3_key: str) -> None:
        with contextlib.suppress(Exception):
            self._get_staging_s3().delete_object(Bucket=self._s3_bucket, Key=s3_key)


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def create_aws_dynamodb_paper_store(
    *,
    table_name: str,
    s3_bucket: str,
    region_name: str = "us-east-1",
    embedder: Embedder | Any,
    reranker: Any | None = None,
    rerank_candidates: int = 20,
    index_name: str = "vector_index",
    s3_prefix: str = "agent-storage/",
    default_search_results: int = 5,
    dynamodb_client: Any | None = None,
    s3_client: Any | None = None,
) -> DynamoDBPaperStore:
    """Create a production AWS ``DynamoDBPaperStore`` backed by real DynamoDB + S3 offload."""
    kwargs: dict[str, Any] = {
        "index_name": index_name,
        "compression": "gzip",
    }
    if dynamodb_client is not None:
        kwargs["client"] = dynamodb_client
    else:
        kwargs["region_name"] = region_name
    if s3_bucket:
        kwargs["s3_bucket"] = s3_bucket
        kwargs["s3_prefix"] = s3_prefix
    if s3_client is not None:
        kwargs["s3_client"] = s3_client

    storage = DynamoDBStorage(table_name, **kwargs)
    return DynamoDBPaperStore(
        storage=storage,
        embedder=embedder,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
        s3_bucket=s3_bucket,
        region_name=region_name,
        staging_s3_client=s3_client,
        default_search_results=default_search_results,
    )


def create_local_dynamodb_paper_store(
    data_dir: str | Path | None = None,
    *,
    table_name: str = "paper-qa-local-agent-storage",
    embedder: Embedder | Any | None = None,
    reranker: Any | None = None,
    rerank_candidates: int = 20,
    dimensions: int = DEFAULT_NEMOTRON_DIMENSIONS,
    index_name: str = "vector_index",
    default_search_results: int = 5,
) -> DynamoDBPaperStore:
    """Create a local offline ``DynamoDBPaperStore`` running real ``strands-dynamodb-storage``."""
    root = Path(data_dir) / "ddb_storage" if data_dir is not None else None
    ddb_client = LocalDynamoDBClient(persist_path=(root / "table.json") if root else None)
    s3_client = LocalS3Client(root_dir=(root / "s3_offload") if root else None)
    storage = DynamoDBStorage(
        table_name,
        client=ddb_client,
        s3_bucket="local-offload-bucket",
        s3_prefix="agent-storage/",
        s3_client=s3_client,
        compression="gzip",
        index_name=index_name,
        vector_search=make_local_vector_search_adapter(ddb_client),
    )
    resolved_embedder = embedder or LocalHashEmbedder(dimensions=dimensions)
    return DynamoDBPaperStore(
        storage=storage,
        embedder=resolved_embedder,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
        s3_bucket="",
        default_search_results=default_search_results,
    )
