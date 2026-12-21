#!/usr/bin/env python3
"""CLI and library for the shared DynamoDB coding-agent changelog.

Stores historical changes, improvements, incidents, and resolved issues off GitHub
in Amazon DynamoDB (`paper-qa-prod-agent-changelog` by default) so coding agents
across separate VMs share long-term institutional memory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import uuid
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key
from botocore.config import Config

# Default prod table name and region; overridable via env vars or CLI flags.
DEFAULT_TABLE_NAME = "paper-qa-prod-agent-changelog"
DEFAULT_REGION = "eu-north-1"
PARTITION_KEY_ALL = "ENTRY"

VALID_KINDS = (
    "change",
    "improvement",
    "issue_resolved",
    "issue_found",
    "incident",
    "revert",
)
VALID_AREAS = (
    "agent",
    "bff",
    "worker",
    "rag",
    "feed",
    "facts",
    "frontend",
    "infra",
    "evals",
    "security",
    "docs",
    "other",
)
VALID_SEVERITIES = ("", "P0", "P1", "P2", "P3")

_SECRET_PATTERNS = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bASIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _detect_git_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except OSError:
        pass
    return ""


def _parse_csv(raw: str) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def build_changelog_item(
    *,
    kind: str,
    area: str,
    title: str,
    summary: str,
    issue_id: str = "",
    commit_sha: str = "",
    files: list[str] | None = None,
    tags: list[str] | None = None,
    severity: str = "",
    agent: str = "",
    verification: str = "",
    entry_id: str = "",
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """Validate fields and build a DynamoDB changelog item."""
    kind_clean = kind.strip().lower()
    if kind_clean not in VALID_KINDS:
        raise ValueError(f"Invalid kind {kind!r}; expected one of {', '.join(VALID_KINDS)}")

    area_clean = area.strip().lower()
    if area_clean not in VALID_AREAS:
        raise ValueError(f"Invalid area {area!r}; expected one of {', '.join(VALID_AREAS)}")

    severity_clean = severity.strip().upper()
    if severity_clean not in VALID_SEVERITIES:
        raise ValueError(
            f"Invalid severity {severity!r}; expected one of P0, P1, P2, P3 (or empty)"
        )

    title_clean = title.strip()
    summary_clean = summary.strip()
    if not title_clean:
        raise ValueError("title must not be empty")
    if not summary_clean:
        raise ValueError("summary must not be empty")

    files_clean = [f.strip() for f in (files or []) if f.strip()]
    tags_clean = sorted({t.strip().lower() for t in (tags or []) if t.strip()})
    issue_clean = issue_id.strip()
    commit_clean = commit_sha.strip()
    agent_clean = agent.strip()
    verification_clean = verification.strip()

    for field_name, val in (
        ("title", title_clean),
        ("summary", summary_clean),
        ("verification", verification_clean),
        ("issue_id", issue_clean),
        ("agent", agent_clean),
        ("tags", " ".join(tags_clean)),
    ):
        if _contains_secret(val):
            raise ValueError(
                f"Refusing to write changelog entry: {field_name} appears to contain a secret/token."
            )

    ts = (now or _utc_now()).astimezone(dt.UTC)
    created_at = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    eid = entry_id.strip() or f"CHG-{ts.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    sk = f"{created_at}#{eid}"

    return {
        "PK": PARTITION_KEY_ALL,
        "SK": sk,
        "GSI1PK": f"AREA#{area_clean}",
        "GSI1SK": sk,
        "GSI2PK": f"KIND#{kind_clean}",
        "GSI2SK": sk,
        "entry_id": eid,
        "created_at": created_at,
        "kind": kind_clean,
        "area": area_clean,
        "title": title_clean,
        "summary": summary_clean,
        "issue_id": issue_clean,
        "commit_sha": commit_clean,
        "files": files_clean,
        "tags": tags_clean,
        "severity": severity_clean,
        "agent": agent_clean,
        "verification": verification_clean,
    }


def _get_table(table_name: str, region: str) -> Any:
    cfg = Config(
        retries={"max_attempts": 3, "mode": "standard"},
        connect_timeout=5,
        read_timeout=15,
    )
    ddb = boto3.resource("dynamodb", region_name=region, config=cfg)
    return ddb.Table(table_name)


def add_entry(table: Any, item: dict[str, Any]) -> dict[str, Any]:
    """Persist a changelog item with conditional insert (no accidental overwrite)."""
    table.put_item(
        Item=item,
        ConditionExpression="attribute_not_exists(PK) AND attribute_not_exists(SK)",
    )
    return item


def _query_entries(
    table: Any,
    *,
    area: str = "",
    kind: str = "",
    since: str = "",
    limit: int = 20,
    max_scanned: int = 500,
    predicate: Any | None = None,
) -> list[dict[str, Any]]:
    area_clean = area.strip().lower()
    kind_clean = kind.strip().lower()
    since_clean = since.strip()

    if area_clean and area_clean not in VALID_AREAS:
        raise ValueError(f"Invalid area {area!r}; expected one of {', '.join(VALID_AREAS)}")
    if kind_clean and kind_clean not in VALID_KINDS:
        raise ValueError(f"Invalid kind {kind!r}; expected one of {', '.join(VALID_KINDS)}")

    query_kwargs: dict[str, Any] = {"ScanIndexForward": False}
    if area_clean:
        query_kwargs["IndexName"] = "GSI1"
        kce = Key("GSI1PK").eq(f"AREA#{area_clean}")
        if since_clean:
            kce = kce & Key("GSI1SK").gte(since_clean)
    elif kind_clean:
        query_kwargs["IndexName"] = "GSI2"
        kce = Key("GSI2PK").eq(f"KIND#{kind_clean}")
        if since_clean:
            kce = kce & Key("GSI2SK").gte(since_clean)
    else:
        kce = Key("PK").eq(PARTITION_KEY_ALL)
        if since_clean:
            kce = kce & Key("SK").gte(since_clean)

    query_kwargs["KeyConditionExpression"] = kce

    results: list[dict[str, Any]] = []
    scanned = 0
    needs_post_filter = bool((area_clean and kind_clean) or predicate is not None)
    page_limit = min(max(limit * 3, 50), 200) if needs_post_filter else limit

    while len(results) < limit and scanned < max_scanned:
        remaining_budget = max_scanned - scanned
        query_kwargs["Limit"] = min(page_limit, remaining_budget)
        resp = table.query(**query_kwargs)
        items = resp.get("Items", [])
        scanned += len(items)
        for item in items:
            if area_clean and item.get("area") != area_clean:
                continue
            if kind_clean and item.get("kind") != kind_clean:
                continue
            if predicate is not None and not predicate(item):
                continue
            results.append(item)
            if len(results) >= limit:
                break
        last_key = resp.get("LastEvaluatedKey")
        if not last_key or not items:
            break
        query_kwargs["ExclusiveStartKey"] = last_key

    return results


def list_recent(
    table: Any,
    *,
    limit: int = 20,
    area: str = "",
    kind: str = "",
    since: str = "",
) -> list[dict[str, Any]]:
    return _query_entries(
        table,
        area=area,
        kind=kind,
        since=since,
        limit=max(1, limit),
    )


def search_entries(
    table: Any,
    query: str,
    *,
    area: str = "",
    kind: str = "",
    since: str = "",
    limit: int = 20,
    max_scanned: int = 500,
) -> list[dict[str, Any]]:
    needle = query.strip().lower()
    if not needle:
        raise ValueError("search query must not be empty")

    def _matches(item: dict[str, Any]) -> bool:
        haystack_parts = [
            str(item.get("entry_id", "")),
            str(item.get("issue_id", "")),
            str(item.get("commit_sha", "")),
            str(item.get("title", "")),
            str(item.get("summary", "")),
            str(item.get("verification", "")),
            str(item.get("area", "")),
            str(item.get("kind", "")),
            " ".join(item.get("files") or []),
            " ".join(item.get("tags") or []),
        ]
        return needle in " ".join(haystack_parts).lower()

    return _query_entries(
        table,
        area=area,
        kind=kind,
        since=since,
        limit=max(1, limit),
        max_scanned=max(1, max_scanned),
        predicate=_matches,
    )


def get_entry(table: Any, identifier: str, *, max_scanned: int = 1000) -> dict[str, Any] | None:
    target = identifier.strip()
    if not target:
        raise ValueError("identifier must not be empty")
    matches = _query_entries(
        table,
        limit=1,
        max_scanned=max_scanned,
        predicate=lambda item: item.get("entry_id") == target or item.get("issue_id") == target,
    )
    return matches[0] if matches else None


def format_entry(item: dict[str, Any], *, verbose: bool = False) -> str:
    created = item.get("created_at", "")
    eid = item.get("entry_id", "")
    kind = item.get("kind", "")
    area = item.get("area", "")
    sev = f" [{item['severity']}]" if item.get("severity") else ""
    issue = f" ({item['issue_id']})" if item.get("issue_id") else ""
    commit = f" @{item['commit_sha']}" if item.get("commit_sha") else ""
    header = f"- {created} | {eid} | {kind}/{area}{sev}{issue}{commit}: {item.get('title', '')}"
    lines = [header]
    summary = str(item.get("summary", "")).strip()
    if summary:
        lines.append(f"  Summary: {summary}")
    if verbose:
        if item.get("files"):
            lines.append(f"  Files: {', '.join(item['files'])}")
        if item.get("tags"):
            lines.append(f"  Tags: {', '.join(item['tags'])}")
        if item.get("verification"):
            lines.append(f"  Verification: {item['verification']}")
        if item.get("agent"):
            lines.append(f"  Agent: {item['agent']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read and write the shared DynamoDB coding-agent changelog."
    )
    parser.add_argument(
        "--table",
        default=os.environ.get("AGENT_CHANGELOG_TABLE_NAME", DEFAULT_TABLE_NAME),
        help=f"DynamoDB table name (default: env AGENT_CHANGELOG_TABLE_NAME or {DEFAULT_TABLE_NAME})",
    )
    parser.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or DEFAULT_REGION,
        help=f"AWS region (default: env AWS_REGION or {DEFAULT_REGION})",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_recent = sub.add_parser("recent", help="List recent changelog entries (newest first).")
    p_recent.add_argument("--limit", type=int, default=20)
    p_recent.add_argument("--area", default="", choices=("", *VALID_AREAS))
    p_recent.add_argument("--kind", default="", choices=("", *VALID_KINDS))
    p_recent.add_argument("--since", default="", help="ISO date/timestamp prefix (e.g. 2026-12-01)")
    p_recent.add_argument("--verbose", "-v", action="store_true")
    p_recent.add_argument("--json", action="store_true", dest="as_json")

    p_search = sub.add_parser("search", help="Search changelog entries by keyword.")
    p_search.add_argument("query", help="Case-insensitive keyword to search for")
    p_search.add_argument("--area", default="", choices=("", *VALID_AREAS))
    p_search.add_argument("--kind", default="", choices=("", *VALID_KINDS))
    p_search.add_argument("--since", default="")
    p_search.add_argument("--limit", type=int, default=20)
    p_search.add_argument("--max-scan", type=int, default=500)
    p_search.add_argument("--verbose", "-v", action="store_true")
    p_search.add_argument("--json", action="store_true", dest="as_json")

    p_get = sub.add_parser("get", help="Fetch one entry by entry_id or issue_id.")
    p_get.add_argument("identifier", help="CHG-... or ISS-... identifier")
    p_get.add_argument("--json", action="store_true", dest="as_json")

    p_add = sub.add_parser("add", help="Append a new entry to the DynamoDB changelog.")
    p_add.add_argument("--kind", required=True, choices=VALID_KINDS)
    p_add.add_argument("--area", required=True, choices=VALID_AREAS)
    p_add.add_argument("--title", required=True, help="Concise imperative summary")
    p_add.add_argument("--summary", required=True, help="Details: root cause, change, or lesson")
    p_add.add_argument("--issue-id", default="", help="Optional ISS-... id from current_issues.md")
    p_add.add_argument("--commit", default="", help="Git commit SHA (auto-detected if omitted)")
    p_add.add_argument("--no-git", action="store_true", help="Do not auto-detect git HEAD SHA")
    p_add.add_argument("--files", default="", help="Comma-separated list of touched file paths")
    p_add.add_argument("--tags", default="", help="Comma-separated list of search tags")
    p_add.add_argument("--severity", default="", choices=VALID_SEVERITIES)
    p_add.add_argument("--agent", default=os.environ.get("CODING_AGENT_NAME", ""))
    p_add.add_argument("--verification", default="", help="How the change/fix was verified")
    p_add.add_argument("--id", default="", dest="entry_id", help="Optional explicit entry_id")
    p_add.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: list[str] | None = None, *, table: Any | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ddb_table = table if table is not None else _get_table(args.table, args.region)

    if args.command == "recent":
        items = list_recent(
            ddb_table,
            limit=args.limit,
            area=args.area,
            kind=args.kind,
            since=args.since,
        )
        if args.as_json:
            print(json.dumps(items, indent=2))
        elif not items:
            print("No changelog entries found.")
        else:
            for item in items:
                print(format_entry(item, verbose=args.verbose))
        return 0

    if args.command == "search":
        items = search_entries(
            ddb_table,
            args.query,
            area=args.area,
            kind=args.kind,
            since=args.since,
            limit=args.limit,
            max_scanned=args.max_scan,
        )
        if args.as_json:
            print(json.dumps(items, indent=2))
        elif not items:
            print(f"No changelog entries matching {args.query!r}.")
        else:
            for item in items:
                print(format_entry(item, verbose=args.verbose))
        return 0

    if args.command == "get":
        item = get_entry(ddb_table, args.identifier)
        if item is None:
            print(f"Entry not found: {args.identifier}", file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps(item, indent=2))
        else:
            print(format_entry(item, verbose=True))
        return 0

    if args.command == "add":
        commit_sha = args.commit.strip()
        if not commit_sha and not args.no_git:
            commit_sha = _detect_git_sha()
        item = build_changelog_item(
            kind=args.kind,
            area=args.area,
            title=args.title,
            summary=args.summary,
            issue_id=args.issue_id,
            commit_sha=commit_sha,
            files=_parse_csv(args.files),
            tags=_parse_csv(args.tags),
            severity=args.severity,
            agent=args.agent,
            verification=args.verification,
            entry_id=args.entry_id,
        )
        add_entry(ddb_table, item)
        if args.as_json:
            print(json.dumps(item, indent=2))
        else:
            print(f"Recorded changelog entry {item['entry_id']} (SK={item['SK']})")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
