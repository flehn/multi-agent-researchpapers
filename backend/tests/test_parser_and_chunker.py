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
