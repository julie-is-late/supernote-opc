"""Notebook-level tests for `.pdf.mark` sidecar parsing (`supernote.notebook.mark`).

Covers the acceptance-criteria cases for issue #409: FILE_TYPE validation, explicit
and missing `sourcePage` page mapping, real-device HIGHLIGHTINFO decoding, and ink
raster extraction. Pixel-level rendering geometry (letterbox, rotation, highlight
compositing) is covered server-side in `tests/server/utils/test_pdf_mark.py`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageChops

from supernote.notebook import exceptions
from supernote.notebook.mark import MarkHighlight, load_mark_sidecar

TEST_DATA_DIR = Path(__file__).parent.parent / "testdata"
BAD_JULIE_HIGHLIGHTINFO_MARK = (
    TEST_DATA_DIR / "bad_julie" / "highlightinfo test.pdf.mark"
)
BAD_JULIE_DOCUMENT_MARK = TEST_DATA_DIR / "bad_julie" / "test-document.pdf.mark"
NELINORY_MARK = TEST_DATA_DIR / "nelinory" / "A5X_TestNote.pdf.mark"
NELINORY_NOTE = TEST_DATA_DIR / "nelinory" / "A5X_TestNote_2.11.26.note"
SCHAEFER_MARK = TEST_DATA_DIR / "schaefer-dev" / "garmin_connect_20260016.pdf.mark"


def test_load_mark_sidecar_accepts_genuine_fixtures() -> None:
    """Real device-generated `.pdf.mark` sidecars parse as MARK containers."""
    for path in (
        BAD_JULIE_HIGHLIGHTINFO_MARK,
        BAD_JULIE_DOCUMENT_MARK,
        NELINORY_MARK,
        SCHAEFER_MARK,
    ):
        sidecar = load_mark_sidecar(path)
        assert sidecar.file_type == "MARK"
        assert len(sidecar.notebook.pages) >= 1


def test_load_mark_sidecar_rejects_note_renamed_as_mark(tmp_path: Path) -> None:
    """A `.note` renamed to `.pdf.mark` is rejected, not silently treated as annotations."""
    wrong_type = tmp_path / "notareal.pdf.mark"
    wrong_type.write_bytes(NELINORY_NOTE.read_bytes())

    with pytest.raises(exceptions.UnsupportedFileFormat, match="FILE_TYPE"):
        load_mark_sidecar(wrong_type)


def test_mark_page_index_prefers_explicit_source_page() -> None:
    """Footer `PAGE<N>` keys map PDF pages to sidecar pages directly."""
    sidecar = load_mark_sidecar(NELINORY_MARK)
    # The A5X fixture footer keys PAGE1/PAGE2 -> positional 1:1 mapping.
    assert [sidecar.pdf_page_index_for(pdf_page) for pdf_page in range(2)] == [0, 1]


def test_mark_page_index_falls_back_when_source_page_missing() -> None:
    """When sidecar pages omit `sourcePage`, mapping falls back to position."""
    sidecar = load_mark_sidecar(NELINORY_MARK)
    for page in sidecar.notebook.pages:
        page._document_page = None
    assert [sidecar.pdf_page_index_for(pdf_page) for pdf_page in range(2)] == [0, 1]
    # Out of range still returns None.
    assert sidecar.pdf_page_index_for(2) is None


def test_highlightinfo_decoded_from_real_device_file() -> None:
    """The device highlighter-tool annotations decode into typed MarkHighlight records."""
    sidecar = load_mark_sidecar(BAD_JULIE_HIGHLIGHTINFO_MARK)
    highlights = sidecar.highlights
    assert len(highlights) == 1
    highlight = highlights[0]
    assert isinstance(highlight, MarkHighlight)
    assert highlight.page == 0
    assert highlight.annotation_type == 0
    assert len(highlight.rects) == 2
    for x0, y0, x1, y1 in highlight.rects:
        assert x1 > x0
        assert y1 > y0
    # Filtering by page returns only that page's annotations.
    assert sidecar.highlights_for(0) == highlights
    assert sidecar.highlights_for(1) == ()


def test_ink_image_extracts_raster_with_requested_size() -> None:
    """Per-page ink extraction returns an RGB raster at the requested size."""
    sidecar = load_mark_sidecar(BAD_JULIE_HIGHLIGHTINFO_MARK)
    image = sidecar.page(0).ink_image(size=(351, 468))
    assert image.size == (351, 468)
    assert image.mode == "RGB"
    # The fixture carries real annotation ink, so not every pixel is white.
    white = Image.new("RGB", image.size, "white")
    assert ImageChops.difference(image, white).getbbox() is not None


def test_pages_view_matches_notebook_pages() -> None:
    """`MarkSidecar.pages` exposes one MarkPage per sidecar page, in order."""
    sidecar = load_mark_sidecar(NELINORY_MARK)
    pages = sidecar.pages
    assert len(pages) == len(sidecar.notebook.pages)
    assert [page.page_number for page in pages] == list(range(len(pages)))
    assert [page.document_page for page in pages] == [
        notebook_page.document_page for notebook_page in sidecar.notebook.pages
    ]
