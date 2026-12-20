"""Tests for PDF/HTML parsing, open-access discovery, and section-aware chunking."""

from __future__ import annotations

import httpx
import pytest
from conftest import build_minimal_pdf
from paper_core.chunker import (
    chunk_paper_document,
    clean_page_text,
    detect_section_heading,
    is_reference_section,
)
from paper_core.models import PaperDocument, PaperMetadata, PaperPage
from paper_core.parser import (
    inspect_url_metadata,
    parse_paper_bytes,
    search_open_access_pdf,
    validate_http_url,
)


def test_parse_pdf_scanned_pdf_and_url_validation() -> None:
    assert validate_http_url("https://example.org/paper") == "https://example.org/paper"
    with pytest.raises(ValueError):
        validate_http_url("ftp://example.org/paper.pdf")

    pdf_bytes = build_minimal_pdf("Attention Is All You Need uses multi-head self-attention.")
    doc = parse_paper_bytes(pdf_bytes, filename="attention.pdf")
    assert doc.metadata.content_type == "application/pdf"
    assert doc.metadata.has_raw_pdf is True
    assert doc.metadata.raw_size_bytes == len(pdf_bytes)
    assert doc.metadata.page_count == 1
    assert len(doc.pages) == 1
    assert "Attention Is All You Need" in doc.pages[0].text

    # Image-only / scanned PDF passes straight through without OCR (pages=[])
    image_only_pdf = build_minimal_pdf("")
    img_doc = parse_paper_bytes(image_only_pdf, filename="scanned.pdf")
    assert img_doc.metadata.has_raw_pdf is True
    assert img_doc.metadata.page_count == 1
    assert img_doc.pages == []


async def test_inspect_webpage_finds_citation_pdf_paywall_and_open_access() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "paywalled" in url:
            return httpx.Response(
                200,
                content=(
                    b"<html><head><title>Locked Paper</title>"
                    b'<meta name="citation_doi" content="10.1000/test.doi" /></head>'
                    b"<body><p>Subscribe to read or purchase PDF for $39.</p></body></html>"
                ),
                headers={"content-type": "text/html"},
            )
        if "api.openalex.org" in url:
            return httpx.Response(
                200,
                json={
                    "title": "Open Paper",
                    "best_oa_location": {"pdf_url": "https://arxiv.org/pdf/2401.00001.pdf"},
                },
            )
        if "journal.example" in url:
            return httpx.Response(
                200,
                content=(
                    b"<html><head><title>Landing Page</title>"
                    b'<meta name="citation_pdf_url" content="/files/paper.pdf" /></head>'
                    b'<body><a href="/files/paper.pdf">Download PDF</a></body></html>'
                ),
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        open_info = await inspect_url_metadata("https://journal.example/abs/1", http_client=client)
        assert open_info["citation_pdf_url"] == "https://journal.example/files/paper.pdf"
        assert open_info["paywall_detected"] is False

        locked_info = await inspect_url_metadata(
            "https://publisher.example/paywalled/1", http_client=client
        )
        assert locked_info["paywall_detected"] is True
        assert locked_info["doi"] == "10.1000/test.doi"

        oa_hits = await search_open_access_pdf(doi="10.1000/test.doi", http_client=client)
        assert len(oa_hits) == 1
        assert oa_hits[0]["pdf_url"] == "https://arxiv.org/pdf/2401.00001.pdf"


def test_detect_section_heading_filters_noise_and_keeps_real_sections() -> None:
    for noisy in (
        "Aaaa",
        "1 Data can be found at:",
        "A ≤",
        "∞> M}",
        "B −ˆB",
        "⩽L(I)",
        "A−1 =",
        "Table 1",
        "Figure 3",
        "MHSGD",
        "https://example.org/data",
    ):
        assert detect_section_heading(noisy) is None, f"Should reject noisy heading: {noisy!r}"

    assert detect_section_heading("Abstract") == "Abstract"
    assert detect_section_heading("References") == "References"
    assert detect_section_heading("1 Introduction") == "1 Introduction"
    assert detect_section_heading("3.2 Experimental Setup") == "3.2 Experimental Setup"
    assert detect_section_heading("MATERIALS AND METHODS") == "Materials And Methods"
    assert detect_section_heading("## Results and Discussion") == "Results and Discussion"


def test_chunker_dehyphenates_flows_across_pages_tags_refs_and_handles_pymupdf_newlines() -> None:
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p_chunk",
            title="LoRA: Low-Rank Adaptation of Large Language Models",
            source_type="link",
            source_ref="https://arxiv.org/abs/2106.09685",
            content_type="application/pdf",
            page_count=3,
            char_count=900,
        ),
        pages=[
            PaperPage(
                page_number=1,
                text=(
                    "LORA: LOW-RANK ADAPTATION OF LARGE LAN-\n"
                    "GUAGE MODELS\n"
                    "Edward Hu\n"
                    "1 INTRODUCTION\n"
                    "Whey protein premeal reduces postpran-\ndial glucose spikes and LoRA reduces "
                    "trainable parameters across layers. This sentence continues smoothly across "
                    "the page boundary"
                ),
            ),
            PaperPage(
                page_number=2,
                text=(
                    "44\n\n"
                    "and finishes cleanly on page two with detailed measurements.\n"
                    "# Epochs\n"
                    "Training ran for 5 epochs with AdamW.\n\n"
                    "REFERENCES\n"
                    "[1] Brown et al. Language Models are Few-Shot Learners. NeurIPS 2020. "
                    "Scaling autoregressive language models to 175 billion parameters."
                ),
            ),
            PaperPage(page_number=3, text="45"),
        ],
    )
    chunks = chunk_paper_document(doc, chunk_chars=1400, overlap_chars=100)
    assert len(chunks) >= 2
    assert "postprandial" in chunks[0].text
    assert "postpran-\ndial" not in chunks[0].text
    assert chunks[0].page_number == 1 and chunks[0].page_end == 2
    assert "Pages 1-2" in chunks[0].formatted_text
    assert chunks[0].is_reference is False
    assert all(c.text.strip() != "45" for c in chunks)
    assert all("Low-Rank Adaptation" not in c.section for c in chunks)
    assert all(c.section != "Epochs" for c in chunks)

    ref_chunks = [c for c in chunks if c.is_reference]
    assert len(ref_chunks) == 1
    assert is_reference_section(ref_chunks[0].section)
    assert clean_page_text("foo-\nbar\n44\nbaz") == "foobar\nbaz"


def test_structural_chunker_preserves_sections_overlap_and_exceeds_old_cap() -> None:
    pages = [
        PaperPage(
            page_number=p,
            text=(
                f"{p}. Section {p} Results\n\n"
                + "\n\n".join(
                    f"Paragraph {p}.{j}: The experimental protocol evaluated metric alpha-{p}-{j} "
                    "across multiple independent runs with consistent variance estimates."
                    for j in range(10)
                )
            ),
        )
        for p in range(1, 8)
    ]
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="long-paper-1",
            title="Long Scientific Paper",
            source_type="upload",
            source_ref="long.pdf",
            content_type="text/plain",
            page_count=len(pages),
            char_count=sum(len(p.text) for p in pages),
        ),
        pages=pages,
    )
    chunks = chunk_paper_document(doc, chunk_chars=700, overlap_chars=140, max_chunks=200)
    assert len(chunks) > 16
    assert any("Section 7 Results" in c.section for c in chunks)

    same_page_pairs = [
        (chunks[i], chunks[i + 1])
        for i in range(len(chunks) - 1)
        if chunks[i].page_number == chunks[i + 1].page_number
        and chunks[i].section == chunks[i + 1].section
    ]
    assert same_page_pairs
    assert any(
        len(set(a.text.split()[-12:]) & set(b.text.split()[:30])) >= 3
        for a, b in same_page_pairs
    )


def _sample_pmc_jats_xml() -> bytes:
    body_para = (
        "In a systematic review and meta-analysis of 49 randomized controlled trials "
        "involving 1,863 healthy adults performing resistance exercise training, dietary "
        "protein supplementation significantly augmented changes in fat-free mass and "
        "one-repetition maximum strength. Breakpoint regression indicated that fat-free "
        "mass gains plateaued around 1.62 g/kg/day with an upper confidence interval near "
        "2.2 g/kg/day across resistance-trained and untrained cohorts. "
    ) * 4
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<pmc-articleset><article>"
        "<front><journal-meta><journal-title-group>"
        "<journal-title>British Journal of Sports Medicine</journal-title>"
        "</journal-title-group></journal-meta>"
        "<article-meta>"
        '<article-id pub-id-type="doi">10.1136/bjsports-2017-097608</article-id>'
        '<article-id pub-id-type="pmc">5867436</article-id>'
        "<title-group><article-title>Protein supplementation and resistance training</article-title></title-group>"
        '<contrib-group><contrib contrib-type="author"><name>'
        "<surname>Morton</surname><given-names>Robert W</given-names>"
        "</name></contrib></contrib-group>"
        "<pub-date><year>2018</year></pub-date>"
        "<abstract><p>Dietary protein augments resistance training gains in muscle mass.</p></abstract>"
        "</article-meta></front>"
        "<body>"
        f"<sec><title>Results</title><p>{body_para}</p>"
        "<table-wrap><label>Table 1</label><caption><p>Summary of pooled effects</p></caption>"
        "<table><thead><tr><th>Outcome</th><th>Effect</th></tr></thead>"
        "<tbody><tr><td>Fat-free mass</td><td>+0.30 kg</td></tr></tbody></table>"
        "</table-wrap>"
        "<fig><label>Figure 1</label><caption><p>Breakpoint dose-response curve.</p></caption></fig>"
        "</sec>"
        "</body>"
        "<back><ref-list><ref><mixed-citation>Tagawa et al. 2020 Dose-response review.</mixed-citation></ref></ref-list></back>"
        "</article></pmc-articleset>"
    ).encode()


def test_parse_pmc_jats_xml_extracts_full_text_tables_and_rejects_abstract_only() -> None:
    xml_bytes = _sample_pmc_jats_xml()
    doc = parse_paper_bytes(
        xml_bytes,
        filename="efetch.fcgi.xml",
        source_type="link",
        source_ref="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC5867436&retmode=xml",
        content_type="text/xml; charset=UTF-8",
    )
    assert doc.metadata.content_type == "application/xml"
    assert doc.metadata.has_raw_pdf is False
    assert doc.metadata.title == "Protein supplementation and resistance training"
    full = doc.full_text
    assert "Robert W Morton" in full
    assert "British Journal of Sports Medicine | 2018 | DOI: 10.1136/bjsports-2017-097608 | PMC5867436" in full
    assert "| Outcome | Effect |" in full
    assert "| Fat-free mass | +0.30 kg |" in full
    assert "Figure 1 Breakpoint dose-response curve." in full
    assert "REFERENCES" in full
    assert "Tagawa et al. 2020" in full

    abstract_only_xml = (
        b"<pmc-articleset><article><front><article-meta>"
        b"<title-group><article-title>Embargoed Paper</article-title></title-group>"
        b"<abstract><p>Only abstract is available.</p></abstract>"
        b"</article-meta></front></article></pmc-articleset>"
    )
    with pytest.raises(ValueError, match="abstract/metadata only"):
        parse_paper_bytes(abstract_only_xml, filename="stub.xml", content_type="application/xml")

    error_xml = b"<eErrorResult><ERROR>Invalid PMC ID</ERROR></eErrorResult>"
    with pytest.raises(ValueError, match="error"):
        parse_paper_bytes(error_xml, filename="err.xml", content_type="application/xml")


@pytest.mark.asyncio
async def test_bot_challenge_detection_and_fetch_rejection() -> None:
    from paper_core.parser import fetch_and_parse_url

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "pubmed.ncbi.nlm.nih.gov" in url:
            return httpx.Response(
                203,
                content=b"<html><head><title>Checking your browser...</title></head><body>Checking your browser... Please wait.</body></html>",
                headers={"content-type": "text/html"},
            )
        if "jissn.biomedcentral.com/track/pdf" in url:
            return httpx.Response(
                200,
                content=b"<html><head><title>Client Challenge</title></head><body>Client Challenge: enable JavaScript and cookies.</body></html>",
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        info = await inspect_url_metadata(
            "https://pubmed.ncbi.nlm.nih.gov/26500462/",
            http_client=client,
        )
        assert info["blocked_by_challenge"] is True
        assert info["paywall_detected"] is False

        with pytest.raises(ValueError, match="anti-bot/browser challenge"):
            await fetch_and_parse_url(
                "https://jissn.biomedcentral.com/track/pdf/10.1186/s12970-015-0100-0",
                http_client=client,
            )


@pytest.mark.asyncio
async def test_search_open_access_pdf_ranks_repo_and_pmc_above_waf_publishers() -> None:
    from paper_core.parser import fetch_and_parse_url

    efetch_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal efetch_calls
        url = str(request.url)
        if "api.openalex.org/works/https://doi.org/10.1007/s40279-025-02285-4" in url:
            return httpx.Response(
                200,
                json={
                    "title": "Dietary Recommendations for Athletes",
                    "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/12513969"},
                    "best_oa_location": {
                        "pdf_url": "https://link.springer.com/content/pdf/10.1007/s40279-025-02285-4.pdf"
                    },
                    "locations": [
                        {
                            "source": {"display_name": "Sports Medicine"},
                            "pdf_url": "https://link.springer.com/content/pdf/10.1007/s40279-025-02285-4.pdf",
                        },
                        {
                            "source": {"display_name": "Leeds Beckett Repository"},
                            "pdf_url": "https://eprints.leedsbeckett.ac.uk/id/eprint/12325/1/paper.pdf",
                        },
                    ],
                },
            )
        if "api.openalex.org/works/https://doi.org/10.1101/2020.02.21.20026252" in url:
            return httpx.Response(
                200,
                json={
                    "title": "Dose-response protein meta-analysis",
                    "best_oa_location": {
                        "pdf_url": "https://academic.oup.com/nutritionreviews/article-pdf/79/1/66/nuaa104.pdf"
                    },
                    "locations": [],
                },
            )
        if "api.biorxiv.org/details/medrxiv/10.1101/2020.02.21.20026252" in url:
            return httpx.Response(
                200,
                json={
                    "collection": [
                        {
                            "title": "Dose-response protein meta-analysis",
                            "version": "2",
                            "jatsxml": "https://www.medrxiv.org/content/early/2020/06/17/2020.02.21.20026252.source.xml",
                        }
                    ]
                },
            )
        if "ebi.ac.uk/europepmc/webservices/rest/search" in url and request.url.params.get("query") == "EXT_ID:26500462":
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [
                            {
                                "pmcid": "PMC4617900",
                                "isOpenAccess": "Y",
                                "title": "High protein diet 3.4 g/kg/d",
                            }
                        ]
                    }
                },
            )
        if "eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi" in url:
            efetch_calls += 1
            if efetch_calls == 1:
                return httpx.Response(429, content=b"Too Many Requests")
            return httpx.Response(
                200,
                content=_sample_pmc_jats_xml(),
                headers={"content-type": "text/xml; charset=UTF-8"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        # 1. Official NCBI PMC XML ranked #1, institutional repo PDF #2, WAF publisher PDF #3
        hits = await search_open_access_pdf(
            doi="10.1007/s40279-025-02285-4",
            http_client=client,
        )
        assert [h["pdf_url"] for h in hits] == [
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC12513969&retmode=xml",
            "https://eprints.leedsbeckett.ac.uk/id/eprint/12325/1/paper.pdf",
            "https://link.springer.com/content/pdf/10.1007/s40279-025-02285-4.pdf",
        ]

        # 2. medRxiv 10.1101 DOI resolves medRxiv PDF + XML ahead of Oxford Academic 403
        preprint_hits = await search_open_access_pdf(
            doi="10.1101/2020.02.21.20026252",
            http_client=client,
        )
        assert preprint_hits[0]["source"] == "medrxiv"
        assert preprint_hits[0]["pdf_url"].endswith("10.1101/2020.02.21.20026252v2.full.pdf")
        assert preprint_hits[1]["source"] == "medrxiv_xml"
        assert preprint_hits[-1]["pdf_url"].startswith("https://academic.oup.com/")

        # 3. PubMed URL (with or without trailing slash) resolves PMCID via EuropePMC fallback
        for pubmed_url in (
            "https://pubmed.ncbi.nlm.nih.gov/26500462/",
            "https://pubmed.ncbi.nlm.nih.gov/26500462",
        ):
            pubmed_hits = await search_open_access_pdf(url=pubmed_url, http_client=client)
            assert len(pubmed_hits) == 1
            assert pubmed_hits[0]["pmcid"] == "PMC4617900"
            assert "eutils.ncbi.nlm.nih.gov" in pubmed_hits[0]["pdf_url"]

        # 4. fetch_and_parse_url retries once on NCBI 429 and parses JATS XML cleanly
        doc, _raw, fname = await fetch_and_parse_url(pubmed_hits[0]["pdf_url"], http_client=client)
        assert efetch_calls == 2
        assert fname.endswith(".xml")
        assert doc.metadata.content_type == "application/xml"
        assert doc.metadata.char_count > 800

