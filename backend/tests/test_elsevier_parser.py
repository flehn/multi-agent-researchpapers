"""Unit tests for Elsevier ScienceDirect Article Retrieval API client, rate limits, and XML parser."""

from __future__ import annotations

import json
import time

import httpx
import pytest
from paper_core.elsevier import (
    ElsevierRateLimitState,
    build_elsevier_article_url,
    extract_sciencedirect_pii,
    is_elsevier_doi,
    is_elsevier_xml,
    resolve_elsevier_credentials,
)
from paper_core.parser import (
    fetch_and_parse_url,
    inspect_url_metadata,
    parse_paper_bytes,
    search_open_access_pdf,
)

SAMPLE_ELSEVIER_FULL_XML = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b'<full-text-retrieval-response xmlns="http://www.elsevier.com/xml/svapi/article/dtd" '
    b'xmlns:ce="http://www.elsevier.com/xml/common/dtd" '
    b'xmlns:dc="http://purl.org/dc/elements/1.1/" '
    b'xmlns:prism="http://prismstandard.org/namespaces/basic/2.0/" '
    b'xmlns:xocs="http://www.elsevier.com/xml/xocs/dtd">'
    b"<coredata>"
    b"<dc:title>Controlled Trial of Solar Energy Storage</dc:title>"
    b"<dc:creator>Doe, Jane</dc:creator>"
    b"<dc:creator>Smith, John</dc:creator>"
    b"<prism:publicationName>Applied Energy</prism:publicationName>"
    b"<prism:coverDate>2026-03-15</prism:coverDate>"
    b"<prism:doi>10.1016/j.apenergy.2026.123456</prism:doi>"
    b"<pii>S0306261926001234</pii>"
    b"<dc:description>We evaluate a new thermal battery design across three grid scenarios.</dc:description>"
    b"</coredata>"
    b"<originalText><xocs:doc><xocs:serial-item><article><body>"
    b"<ce:sections>"
    b"<ce:section><ce:section-title>1. Introduction</ce:section-title>"
    b"<ce:para>"
    + (b"Grid-scale thermal storage reduces curtailment under high renewable penetration. " * 14)
    + b"</ce:para>"
    b"<ce:section><ce:section-title>1.1 Experimental Setup</ce:section-title>"
    b"<ce:para>"
    + (b"We instrumented twelve pilot modules and logged hourly efficiency metrics over 90 days. " * 12)
    + b"</ce:para>"
    b"<ce:table><ce:label>Table 1</ce:label><caption><ce:simple-para>Efficiency summary</ce:simple-para></caption>"
    b"<tgroup><tbody><row><entry>Metric</entry><entry>Value</entry></row>"
    b"<row><entry>Round-trip</entry><entry>84.2%</entry></row></tbody></tgroup></ce:table>"
    b"<ce:figure><ce:label>Fig. 1</ce:label><caption><ce:simple-para>Thermal profile</ce:simple-para></caption></ce:figure>"
    b"</ce:section></ce:section>"
    b"</ce:sections></body>"
    b"<tail><ce:bibliography><ce:bib-reference>Alpha et al. (2025) Grid Storage Review.</ce:bib-reference></ce:bibliography></tail>"
    b"</article></xocs:serial-item></xocs:doc></originalText>"
    b"</full-text-retrieval-response>"
)

SAMPLE_ELSEVIER_ABSTRACT_ONLY_XML = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b'<full-text-retrieval-response xmlns="http://www.elsevier.com/xml/svapi/article/dtd" '
    b'xmlns:dc="http://purl.org/dc/elements/1.1/" '
    b'xmlns:prism="http://prismstandard.org/namespaces/basic/2.0/">'
    b"<coredata>"
    b"<dc:title>Paywalled Elsevier Study</dc:title>"
    b"<prism:doi>10.1016/j.cell.2026.999999</prism:doi>"
    b"<dc:description>Only the abstract is available without entitlement.</dc:description>"
    b"</coredata>"
    b"</full-text-retrieval-response>"
)


class _FakeSecretsClient:
    def __init__(self, secret_string: str) -> None:
        self._secret_string = secret_string
        self.calls = 0

    def get_secret_value(self, *, SecretId: str) -> dict[str, str]:
        self.calls += 1
        return {"SecretString": self._secret_string}


def test_extract_pii_and_url_helpers() -> None:
    assert (
        extract_sciencedirect_pii(
            "https://www.sciencedirect.com/science/article/pii/S0306261926001234?via=ihub"
        )
        == "S0306261926001234"
    )
    assert (
        extract_sciencedirect_pii(
            "https://www.sciencedirect.com/science/article/abs/pii/S0168169926003856"
        )
        == "S0168169926003856"
    )
    assert (
        extract_sciencedirect_pii("https://linkinghub.elsevier.com/retrieve/pii/S0306261926001234")
        == "S0306261926001234"
    )
    assert is_elsevier_doi("10.1016/j.apenergy.2026.123456")
    assert not is_elsevier_doi("10.1038/s41586-026-00001-0")
    url = build_elsevier_article_url(pii="S0306261926001234")
    assert url == "https://api.elsevier.com/content/article/pii/S0306261926001234?view=FULL"
    assert "apiKey" not in url


def test_resolve_elsevier_credentials_json_and_plaintext() -> None:
    sm_json = _FakeSecretsClient(json.dumps({"api_key": "k-123", "insttoken": "inst-456"}))
    creds = resolve_elsevier_credentials(
        secret_arn="prod_elsevier_api_key_research_papers",
        secrets_client=sm_json,
    )
    assert creds.api_key == "k-123"
    assert creds.insttoken == "inst-456"
    assert sm_json.calls == 1

    sm_plain = _FakeSecretsClient("plain-key-789")
    creds_plain = resolve_elsevier_credentials(
        secret_arn="prod_elsevier_api_key_research_papers",
        secrets_client=sm_plain,
    )
    assert creds_plain.api_key == "plain-key-789"
    assert creds_plain.insttoken == ""


def test_parse_elsevier_full_xml_and_reject_abstract_only() -> None:
    assert is_elsevier_xml(SAMPLE_ELSEVIER_FULL_XML, "text/xml")
    doc = parse_paper_bytes(
        SAMPLE_ELSEVIER_FULL_XML,
        filename="S0306261926001234.xml",
        source_type="link",
        source_ref="https://www.sciencedirect.com/science/article/pii/S0306261926001234",
        content_type="text/xml",
    )
    assert doc.metadata.content_type == "application/xml"
    assert doc.metadata.title == "Controlled Trial of Solar Energy Storage"
    assert "DOI: 10.1016/j.apenergy.2026.123456" in doc.full_text
    assert "PII: S0306261926001234" in doc.full_text
    assert "1. Introduction" in doc.full_text
    assert "| Round-trip | 84.2% |" in doc.full_text
    assert "Fig. 1 Thermal profile" in doc.full_text
    assert "REFERENCES" in doc.full_text
    # Nested <ce:section> text must appear only once (no duplicate traversal)
    assert doc.full_text.count("1.1 Experimental Setup") == 1

    with pytest.raises(ValueError, match="paywalled"):
        parse_paper_bytes(
            SAMPLE_ELSEVIER_ABSTRACT_ONLY_XML,
            filename="paywalled.xml",
            source_type="link",
            content_type="text/xml",
        )


@pytest.mark.asyncio
async def test_search_and_fetch_sciencedirect_with_headers_and_throttle_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ELSEVIER_API_KEY", "test-elsevier-key")
    monkeypatch.setenv("ELSEVIER_INSTTOKEN", "test-inst-token")
    monkeypatch.setenv("ELSEVIER_MIN_INTERVAL_SECONDS", "0")

    seen_headers: list[dict[str, str]] = []
    api_calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org":
            return httpx.Response(
                200,
                json={
                    "title": "Controlled Trial of Solar Energy Storage",
                    "ids": {"doi": "https://doi.org/10.1016/j.apenergy.2026.123456"},
                    "locations": [
                        {
                            "landing_page_url": "https://www.sciencedirect.com/science/article/pii/S0306261926001234",
                            "pdf_url": "https://www.sciencedirect.com/science/article/pii/S0306261926001234/pdfft",
                            "source": {"display_name": "Applied Energy"},
                        }
                    ],
                },
            )
        if request.url.host == "api.elsevier.com":
            api_calls["count"] += 1
            seen_headers.append(dict(request.headers))
            assert "test-elsevier-key" not in str(request.url)
            if api_calls["count"] == 1:
                # Simulate per-second throttling 429 (no QUOTA_EXCEEDED)
                return httpx.Response(
                    429,
                    headers={
                        "X-ELS-Status": "RATE_LIMIT_EXCEEDED",
                        "Retry-After": "0.01",
                    },
                )
            return httpx.Response(
                200,
                content=SAMPLE_ELSEVIER_FULL_XML,
                headers={
                    "content-type": "text/xml; charset=utf-8",
                    "X-RateLimit-Limit": "50000",
                    "X-RateLimit-Remaining": "49998",
                    "X-RateLimit-Reset": str(int(time.time()) + 604800),
                },
            )
        if request.url.host == "www.sciencedirect.com":
            return httpx.Response(403, text="Forbidden")
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        # 1. inspect_url_metadata marks WAF 403 on sciencedirect.com as blocked_by_challenge
        info = await inspect_url_metadata(
            "https://www.sciencedirect.com/science/article/pii/S0306261926001234",
            http_client=client,
        )
        assert info["blocked_by_challenge"] is True

        # 2. search_open_access_pdf ranks ScienceDirect API XML above WAF web PDF
        hits = await search_open_access_pdf(
            doi="10.1016/j.apenergy.2026.123456",
            http_client=client,
        )
        assert hits
        assert hits[0]["source"] == "sciencedirect_api"
        assert hits[0]["format"] == "elsevier_xml"
        assert hits[0]["pdf_url"] == "https://api.elsevier.com/content/article/pii/S0306261926001234?view=FULL"

        # 3. Direct ScienceDirect web URL automatically routes through api.elsevier.com with headers
        doc, _raw, fname = await fetch_and_parse_url(
            "https://www.sciencedirect.com/science/article/pii/S0306261926001234",
            http_client=client,
        )
        assert api_calls["count"] == 2  # retried once after throttling 429
        assert seen_headers[0].get("x-els-apikey") == "test-elsevier-key"
        assert seen_headers[0].get("x-els-insttoken") == "test-inst-token"
        assert seen_headers[0].get("accept") == "text/xml"
        assert doc.metadata.title == "Controlled Trial of Solar Energy Storage"
        assert fname.endswith(".xml")


@pytest.mark.asyncio
async def test_elsevier_quota_exceeded_trips_circuit_breaker_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ELSEVIER_API_KEY", "test-elsevier-key")
    monkeypatch.setenv("ELSEVIER_MIN_INTERVAL_SECONDS", "0")

    calls = {"count": 0}
    future_reset = int(time.time()) + 3600

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(
            429,
            headers={
                "X-ELS-Status": "QUOTA_EXCEEDED - Quota Exceeded",
                "X-RateLimit-Reset": str(future_reset),
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="weekly quota exceeded"):
            await fetch_and_parse_url(
                "https://api.elsevier.com/content/article/pii/S0306261926001234?view=FULL",
                http_client=client,
            )
        assert calls["count"] == 1  # never retried on weekly quota exhaustion

        # Subsequent call fails fast locally without touching network
        with pytest.raises(ValueError, match="weekly quota is exhausted"):
            await fetch_and_parse_url(
                "https://api.elsevier.com/content/article/pii/S0306261926001234?view=FULL",
                http_client=client,
            )
        assert calls["count"] == 1

        # And search_open_access_pdf stops emitting sciencedirect_api candidates while exhausted
        hits = await search_open_access_pdf(
            url="https://www.sciencedirect.com/science/article/pii/S0306261926001234",
            http_client=client,
        )
        assert all(c.get("source") != "sciencedirect_api" for c in hits)


def test_rate_limit_state_proactive_zero_remaining_trips_breaker() -> None:
    limiter = ElsevierRateLimitState(min_interval_seconds=0.0)
    now = 1_800_000_000.0
    hit = limiter.record_response_headers(
        status_code=200,
        headers={
            "X-RateLimit-Limit": "50000",
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": str(int(now + 1800)),
        },
        now_epoch=now,
    )
    assert hit is True
    assert limiter.is_quota_exhausted(now_epoch=now + 10)
    assert not limiter.is_quota_exhausted(now_epoch=now + 1900)
