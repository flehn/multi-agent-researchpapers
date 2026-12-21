"""Offline tests for SSRF-safe HTML figure/diagram extraction and store integration."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.embedder import LocalHashEmbedder
from paper_core.html_visuals import (
    MAX_HTML_IMAGE_DIM,
    extract_html_visual_assets_and_blocks,
)
from paper_core.parser import parse_paper_bytes
from paper_core.store import abuild_document_view_payload
from PIL import Image


def _make_image_bytes(
    width: int,
    height: int,
    *,
    fmt: str = "PNG",
    color: tuple[int, ...] = (30, 110, 210),
    mode: str = "RGB",
) -> bytes:
    img = Image.new(mode, (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class _SpyMultimodalEmbedder(LocalHashEmbedder):
    def __init__(self, dimensions: int = 128) -> None:
        super().__init__(dimensions=dimensions)
        self.multimodal_calls: list[dict[str, Any]] = []

    async def embed_multimodal(
        self,
        *,
        text: str = "",
        image_bytes: bytes | None = None,
        image_mime_type: str = "image/png",
        purpose: str = "document",
    ) -> list[float]:
        self.multimodal_calls.append(
            {
                "text": text,
                "image_len": len(image_bytes or b""),
                "image_mime_type": image_mime_type,
                "purpose": purpose,
            }
        )
        return await self.embed(text or "visual figure", purpose=purpose)


@pytest.mark.asyncio
async def test_extract_html_figures_webp_resize_captions_and_page_blocks() -> None:
    """HTML <figure>/<img> assets (including WebP and relative URLs) normalize to PNG/JPEG with page blocks."""
    webp_large = _make_image_bytes(2200, 1200, fmt="WEBP", color=(20, 90, 170))
    rgba_png = _make_image_bytes(420, 280, fmt="PNG", color=(180, 40, 40, 180), mode="RGBA")
    jpg_photo = _make_image_bytes(480, 320, fmt="JPEG", color=(40, 160, 80))
    tiny_icon = _make_image_bytes(48, 48, fmt="PNG", color=(10, 10, 10))
    thin_banner = _make_image_bytes(1200, 30, fmt="PNG", color=(200, 200, 200))

    filler_p1 = "Agent evaluation requires realistic tasks and deterministic graders. " * 70
    filler_p2 = "Pass@k measures capability while pass^k measures consistency across trials. " * 70
    html = f"""
    <html>
      <head><title>Demystifying Evals</title></head>
      <body>
        <nav><img src="https://cdn.example.org/nav-logo.png" width="240" height="120" /></nav>
        <article>
          <h1>Demystifying Evals for AI Agents</h1>
          <p>{filler_p1}</p>
          <figure>
            <img src="https://cdn.example.org/fig1.png?w=2560&amp;fm=webp" width="2200" height="1200" alt="" />
            <figcaption>In a simple eval, an agent processes a prompt and a grader scores the output.</figcaption>
          </figure>
          <img src="https://cdn.example.org/icon.svg" alt="vector icon" />
          <img src="https://cdn.example.org/tiny-attr.png" width="24" height="24" />
          <img src="https://cdn.example.org/tiny-decoded.png" alt="small icon" />
          <img src="https://cdn.example.org/banner.png" alt="divider banner" />
          <img src="data:image/png;base64,iVBORw0KGgo=" alt="inline data uri" />
          <p>{filler_p2}</p>
          <figure>
            <img src="/assets/fig2-alpha.png" alt="Fallback alt" />
            <figcaption>pass@k and pass^k diverge as trials increase across agent rollouts.</figcaption>
          </figure>
          <h2>Architecture Summary</h2>
          <img srcset="/assets/small.jpg 400w, /assets/fig3-high.jpg 1200w" alt="Swiss cheese defense layers" />
        </article>
        <footer><img src="https://cdn.example.org/footer-badge.png" width="300" height="150" /></footer>
      </body>
    </html>
    """.encode()

    routes: dict[str, tuple[bytes, str]] = {
        "https://cdn.example.org/fig1.png?w=2560&fm=webp": (webp_large, "image/webp"),
        "https://cdn.example.org/tiny-decoded.png": (tiny_icon, "image/png"),
        "https://cdn.example.org/banner.png": (thin_banner, "image/png"),
        "https://research.example.org/assets/fig2-alpha.png": (rgba_png, "image/png"),
        "https://research.example.org/assets/fig3-high.jpg": (jpg_photo, "image/jpeg"),
    }
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        requested_urls.append(u)
        if u in routes:
            body, ct = routes[u]
            return httpx.Response(200, content=body, headers={"content-type": ct})
        return httpx.Response(404)

    doc = parse_paper_bytes(
        html,
        filename="demystifying.html",
        source_type="link",
        source_ref="https://research.example.org/posts/evals",
        content_type="text/html",
    )
    assert len(doc.pages) >= 2

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extracted, blocks_by_page = await extract_html_visual_assets_and_blocks(
            html,
            base_url="https://research.example.org/posts/evals",
            paper_id=doc.metadata.paper_id,
            pages=doc.pages,
            http_client=client,
            dns_resolver=lambda _host: ["93.184.216.34"],
        )

    # Nav/footer/SVG/data-URI/tiny-attr URLs must never even be fetched.
    assert not any("nav-logo" in u or "footer-badge" in u or "icon.svg" in u or "tiny-attr" in u for u in requested_urls)

    assert len(extracted) == 3
    a1, b1 = extracted[0]
    a2, b2 = extracted[1]
    a3, _b3 = extracted[2]

    # Figure 1: WebP downscaled cleanly to MAX_HTML_IMAGE_DIM and converted to PNG.
    assert a1.mime_type == "image/png"
    assert a1.width == MAX_HTML_IMAGE_DIM
    assert a1.height < MAX_HTML_IMAGE_DIM
    assert b1.startswith(b"\x89PNG\r\n\x1a\n")
    assert "simple eval" in a1.caption

    # Figure 2: relative URL resolved, RGBA composited to opaque RGB PNG, mapped to later page.
    assert a2.mime_type == "image/png"
    assert a2.page_number > a1.page_number
    assert "pass@k" in a2.caption
    with Image.open(io.BytesIO(b2)) as decoded2:
        assert decoded2.mode == "RGB"

    # Figure 3: srcset picked highest width (1200w), preserved JPEG, alt caption used.
    assert a3.mime_type == "image/jpeg"
    assert a3.caption == "Swiss cheese defense layers"

    # Ordered page blocks include inline figure_image entries for pages with visuals.
    assert a1.page_number in blocks_by_page
    p1_types = [blk.block_type for blk in blocks_by_page[a1.page_number]]
    assert "figure_image" in p1_types and "paragraph" in p1_types


@pytest.mark.asyncio
async def test_extract_html_figures_blocks_ssrf_private_ips_and_redirects() -> None:
    """SSRF guard rejects localhost, metadata IPs, private DNS answers, and redirects to private hosts."""
    valid_png = _make_image_bytes(300, 200, fmt="PNG", color=(50, 90, 150))
    html = b"""
    <html><body><article>
      <p>Security test article with malicious image URLs.</p>
      <img src="http://127.0.0.1/local.png" alt="loopback" />
      <img src="http://localhost/local2.png" alt="localhost" />
      <img src="http://169.254.169.254/latest/meta-data/iam" alt="aws metadata" />
      <img src="http://10.0.0.9/internal.png" alt="rfc1918" />
      <img src="http://[::1]/ipv6-loopback.png" alt="ipv6 loopback" />
      <img src="https://rebind.example.org/private.png" alt="dns rebind" />
      <img src="https://cdn.example.org/redirect-to-meta.png" alt="redirect ssrf" />
      <img src="https://cdn.example.org/html-disguised.png" alt="html masquerade" />
      <img src="https://cdn.example.org/safe-diagram.png" alt="Legitimate public diagram" />
    </article></body></html>
    """
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        requested_urls.append(u)
        if u == "https://cdn.example.org/redirect-to-meta.png":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})
        if u == "https://cdn.example.org/html-disguised.png":
            return httpx.Response(200, content=b"<html>not an image</html>", headers={"content-type": "text/html"})
        if u == "https://cdn.example.org/safe-diagram.png":
            return httpx.Response(200, content=valid_png, headers={"content-type": "image/png"})
        return httpx.Response(200, content=valid_png, headers={"content-type": "image/png"})

    def fake_dns(host: str) -> list[str]:
        if host == "rebind.example.org":
            return ["10.20.30.40"]
        return ["93.184.216.34"]

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extracted, _ = await extract_html_visual_assets_and_blocks(
            html,
            base_url="https://example.org/paper",
            paper_id="sec001",
            http_client=client,
            dns_resolver=fake_dns,
        )

    assert len(extracted) == 1
    assert extracted[0][0].caption == "Legitimate public diagram"
    # None of the internal/private/metadata targets were ever contacted.
    assert not any(
        bad in u
        for u in requested_urls
        for bad in ("127.0.0.1", "localhost", "169.254.169.254", "10.0.0.9", "[::1]", "rebind.example.org")
    )


@pytest.mark.asyncio
async def test_html_paper_store_saves_indexes_and_serves_visual_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DynamoDBPaperStore extracts HTML figures, indexes them multimodally, and serves them via API."""
    import paper_core.dynamodb_store as ddb_store_mod

    diagram_1 = _make_image_bytes(600, 360, fmt="WEBP", color=(40, 120, 200))
    diagram_2 = _make_image_bytes(520, 340, fmt="PNG", color=(180, 90, 40))

    html_bytes = b"""
    <html>
      <head><title>Evaluation Harness Design</title></head>
      <body>
        <article>
          <h1>Evaluation Harness Design</h1>
          <p>Evaluating multi-step AI agents requires isolated environments and graders.</p>
          <figure>
            <img src="https://assets.example.org/diagram-1.webp" />
            <figcaption>Figure 1: Simple agent evaluation loop with prompt and grader.</figcaption>
          </figure>
          <p>Combining automated code graders with human calibration improves reliability.</p>
          <figure>
            <img src="https://assets.example.org/diagram-2.png" />
            <figcaption>Figure 2: Layered evaluation strategy modeled on Swiss Cheese defense.</figcaption>
          </figure>
        </article>
      </body>
    </html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("diagram-1.webp"):
            return httpx.Response(200, content=diagram_1, headers={"content-type": "image/webp"})
        if u.endswith("diagram-2.png"):
            return httpx.Response(200, content=diagram_2, headers={"content-type": "image/png"})
        return httpx.Response(404)

    async def _offline_extract(*args: Any, **kwargs: Any) -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await extract_html_visual_assets_and_blocks(
                *args,
                http_client=client,
                dns_resolver=lambda _host: ["93.184.216.34"],
                **kwargs,
            )

    monkeypatch.setattr(ddb_store_mod, "extract_html_visual_assets_and_blocks", _offline_extract)

    embedder = _SpyMultimodalEmbedder(dimensions=128)
    store = create_local_dynamodb_paper_store(tmp_path, embedder=embedder, dimensions=128)

    doc = parse_paper_bytes(
        html_bytes,
        filename="eval_design.html",
        source_type="link",
        source_ref="https://research.example.org/eval-design",
        content_type="text/html",
    )
    saved = await store.asave(doc, raw_bytes=html_bytes, raw_filename="eval_design.html")

    assert saved.metadata.visual_asset_count == 2
    assert len(saved.visual_assets) == 2
    assert len(embedder.multimodal_calls) == 2
    assert all(a.kind == "embedded_image" and a.mime_type == "image/png" for a in saved.visual_assets)

    # Document viewer payload exposes visual_assets + interleaved figure_image blocks.
    payload = await abuild_document_view_payload(store, saved.metadata.paper_id)
    assert payload is not None
    assert len(payload["visual_assets"]) == 2
    page_blocks = payload["pages"][0]["blocks"]
    assert any(b["block_type"] == "figure_image" for b in page_blocks)
    assert any(b["block_type"] == "paragraph" for b in page_blocks)

    # Visual endpoint serves the normalized PNG bytes cleanly.
    asset_id = saved.visual_assets[0].asset_id
    cfg = Settings(paper_store_backend="local", data_dir=str(tmp_path), enable_decision_model=False)
    client = TestClient(create_app(settings=cfg, paper_store=store))
    resp = client.get(f"/papers/{saved.metadata.paper_id}/visuals/{asset_id}")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.asyncio
async def test_html_visual_extraction_failure_fails_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unexpected error during HTML image extraction must never break HTML paper ingestion."""
    import paper_core.dynamodb_store as ddb_store_mod

    async def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated extractor failure")

    monkeypatch.setattr(ddb_store_mod, "extract_html_visual_assets_and_blocks", _boom)

    html_bytes = b"<html><body><article><p>Fallback paper body with image.</p><img src='https://x.test/a.png'/></article></body></html>"
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    doc = parse_paper_bytes(
        html_bytes,
        filename="failopen.html",
        source_type="link",
        source_ref="https://x.test/paper",
        content_type="text/html",
    )
    saved = await store.asave(doc, raw_bytes=html_bytes, raw_filename="failopen.html")
    assert saved.metadata.paper_id == doc.metadata.paper_id
    assert saved.visual_assets == []
    assert saved.metadata.visual_asset_count == 0


@pytest.mark.asyncio
async def test_backfill_html_visuals_upgrades_legacy_zero_visual_html_paper_in_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy zero-visual HTML papers upgrade in place (same paper_id & owners) and remain idempotent."""
    import paper_core.dynamodb_store as ddb_store_mod

    diagram = _make_image_bytes(500, 320, fmt="WEBP", color=(60, 140, 210))
    html_bytes = b"""
    <html><body><article>
      <h1>Legacy HTML Article</h1>
      <p>Stored before HTML visual extraction existed.</p>
      <figure>
        <img src="https://assets.example.org/legacy-fig.webp" />
        <figcaption>Figure 1: Backfilled diagram from stored raw HTML.</figcaption>
      </figure>
    </article></body></html>
    """

    # Simulate legacy ingestion where no visuals were extracted on initial save.
    async def _empty_extract(*_args: Any, **_kwargs: Any) -> tuple[list[Any], dict[int, Any]]:
        return [], {}

    monkeypatch.setattr(ddb_store_mod, "extract_html_visual_assets_and_blocks", _empty_extract)

    embedder = _SpyMultimodalEmbedder(dimensions=128)
    store = create_local_dynamodb_paper_store(tmp_path, embedder=embedder, dimensions=128)
    doc = parse_paper_bytes(
        html_bytes,
        filename="legacy.html",
        source_type="link",
        source_ref="https://research.example.org/legacy-article",
        content_type="text/html",
    )
    doc.metadata.added_by_user_ids = ["original-owner-123"]
    saved = await store.asave(doc, raw_bytes=html_bytes, raw_filename="legacy.html")
    assert saved.metadata.visual_asset_count == 0
    assert saved.visual_assets == []

    # Now enable the offline HTML extractor and backfill using the already-stored raw HTML bytes.
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("legacy-fig.webp"):
            return httpx.Response(200, content=diagram, headers={"content-type": "image/webp"})
        return httpx.Response(404)

    async def _offline_extract(*args: Any, **kwargs: Any) -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await extract_html_visual_assets_and_blocks(
                *args,
                http_client=client,
                dns_resolver=lambda _host: ["93.184.216.34"],
                **kwargs,
            )

    monkeypatch.setattr(ddb_store_mod, "extract_html_visual_assets_and_blocks", _offline_extract)

    added = await store.abackfill_html_visuals(saved.metadata.paper_id)
    assert added == 1

    upgraded = await store.aget(saved.metadata.paper_id)
    assert upgraded is not None
    assert upgraded.metadata.paper_id == saved.metadata.paper_id
    assert upgraded.metadata.added_by_user_ids == ["original-owner-123"]
    assert upgraded.metadata.visual_asset_count == 1
    assert len(upgraded.visual_assets) == 1
    assert len(embedder.multimodal_calls) == 1

    # Second call is a no-op (idempotent once visuals exist).
    assert await store.abackfill_html_visuals(saved.metadata.paper_id) == 0

