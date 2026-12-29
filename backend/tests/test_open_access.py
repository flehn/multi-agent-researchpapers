"""DOI lookup by title and open repository copies without a direct PDF address."""

from __future__ import annotations

import httpx
import pytest
from conftest import build_minimal_pdf
from paper_core.open_access import query_matches_title, resolve_doi_by_title, titles_match
from paper_core.parser import fetch_and_parse_url, search_open_access_pdf

SMART = (
    "What Makes You Think You're so Smart? Measured Abilities, Personality, and Sex Differences "
    "in Relation to Self-Estimates of Multiple Intelligences"
)
TENSIONS = "Navigating expectation–evidence tensions in musculoskeletal physiotherapy"
NVA_ID = "01a085d2d3d8-2d660f90-12ae-41ae-8063-8480dc5106af"
FILE_ID = "301eed41-7f04-4d44-b3f0-777d37694fbc"
FILE_LINK = f"https://api.nva.unit.no/publication/{NVA_ID}/filelink/{FILE_ID}"


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)


def test_title_matching() -> None:
    assert titles_match(SMART, "What makes you think you’re so smart")
    assert not titles_match("Deep learning", "Deep learning for cats")
    assert query_matches_title(f"{SMART} Visser Ashton Vernon", SMART)
    assert not query_matches_title(SMART, "The contribution of star scientists to overall sex differences")
    assert not query_matches_title(TENSIONS, "Cosmological Tensions as Consistency Conditions")


async def test_doi_lookup_joins_the_subtitle_and_checks_the_authors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.crossref.org"
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {"DOI": "10.1/other", "title": ["Impostor fears"], "author": [{"family": "Ferrari"}]},
                        {
                            "DOI": "10.1027/1614-0001.29.1.35",
                            "title": ["What Makes You Think You're so Smart?"],
                            "subtitle": [SMART.split("? ")[1]],
                            "author": [{"family": "Visser"}, {"family": "Ashton"}],
                        },
                    ]
                }
            },
        )

    async with _client(handler) as client:
        found = await resolve_doi_by_title(SMART, authors="Beth A. Visser", http_client=client)
        assert found == "10.1027/1614-0001.29.1.35"


async def test_doi_lookup_falls_back_to_openalex_and_refuses_other_authors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.crossref.org":
            return httpx.Response(503)
        work = {
            "title": SMART,
            "doi": "https://doi.org/10.1027/X",
            "authorships": [{"author": {"display_name": "Beth A. Visser"}}],
        }
        return httpx.Response(200, json={"results": [work]})

    async with _client(handler) as client:
        assert await resolve_doi_by_title(SMART, authors="B. Visser", http_client=client) == "10.1027/x"
        assert await resolve_doi_by_title(SMART, authors="J. Ferrari", http_client=client) == ""
        assert await resolve_doi_by_title("Deep learning", http_client=client) == ""


def _repository_handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "api.openalex.org/works/https://doi.org/10.1016/j.msksp" in url:
        return httpx.Response(
            200,
            json={
                "title": TENSIONS,
                "ids": {"doi": "https://doi.org/10.1016/j.msksp.2026.103659"},
                "open_access": {"is_oa": True, "oa_url": "https://journal.example/article/pdf"},
                "best_oa_location": {"license": "cc-by", "pdf_url": "https://journal.example/article/pdf"},
                "locations": [
                    {"is_oa": True, "landing_page_url": "https://doi.org/10.1016/j.msksp.2026.103659"},
                    {"is_oa": False, "landing_page_url": "https://closed.example/1"},
                    {"is_oa": True, "landing_page_url": "https://hdl.handle.net/11250/5567061"},
                    {"is_oa": True, "landing_page_url": "https://repo.example/item/7"},
                ],
            },
        )
    if request.url.host == "hdl.handle.net":
        return httpx.Response(302, headers={"location": f"https://nva.sikt.no/registration/{NVA_ID}"})
    if request.url.host == "nva.sikt.no":
        return httpx.Response(200, html="<html><script src='app.js'></script></html>")
    if url == f"https://api.nva.unit.no/publication/{NVA_ID}":
        closed = {"type": "InternalFile", "mimeType": "application/pdf", "identifier": "secret"}
        opened = {"type": "OpenFile", "mimeType": "application/pdf", "identifier": FILE_ID}
        return httpx.Response(200, json={"associatedArtifacts": [closed, opened]})
    if url == FILE_LINK:
        return httpx.Response(200, json={"id": "https://bucket.example/file?X-Amz-Signature=abc"})
    if request.url.host == "bucket.example":
        return httpx.Response(200, content=build_minimal_pdf("Tensions"), headers={"content-type": "application/pdf"})
    if url == "https://repo.example/item/7":
        return httpx.Response(200, html='<html><meta name="citation_pdf_url" content="/files/7.pdf"></html>')
    if request.url.host == "export.arxiv.org":
        entry = "<entry><title>Cosmological Tensions</title><id>http://arxiv.org/abs/1</id></entry>"
        return httpx.Response(200, text=f'<feed xmlns="http://www.w3.org/2005/Atom">{entry}</feed>')
    assert request.url.host != "closed.example"
    return httpx.Response(404)


async def test_open_repository_pages_become_pdf_candidates() -> None:
    async with _client(_repository_handler) as client:
        hits = await search_open_access_pdf(
            doi="10.1016/j.msksp.2026.103659", query=TENSIONS, http_client=client
        )
        assert [h["pdf_url"] for h in hits] == [
            "https://journal.example/article/pdf",
            FILE_LINK,
            "https://repo.example/files/7.pdf",
        ]
        assert all(h["open_access"] == "yes" and h["license"] == "cc-by" for h in hits)

        doc, raw, _ = await fetch_and_parse_url(FILE_LINK, http_client=client)
        assert raw.startswith(b"%PDF")
        assert "Signature" not in doc.metadata.model_dump_json()


async def test_signed_link_is_not_in_the_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "bucket.example":
            return httpx.Response(403)
        return httpx.Response(200, json={"id": "https://bucket.example/file?X-Amz-Signature=abc"})

    async with _client(handler) as client:
        with pytest.raises(ValueError, match="HTTP 403") as err:
            await fetch_and_parse_url(FILE_LINK, http_client=client)
    assert "Signature" not in str(err.value)


async def test_title_search_ignores_other_papers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org":
            wrong = {
                "title": "Love and Work",
                "ids": {"doi": "https://doi.org/10.1016/j.wrong"},
                "best_oa_location": {"pdf_url": "https://wrong.example/a.pdf"},
            }
            return httpx.Response(200, json={"results": [wrong]})
        return _repository_handler(request)

    async with _client(handler) as client:
        assert await search_open_access_pdf(query=SMART, http_client=client) == []
