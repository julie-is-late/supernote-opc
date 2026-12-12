"""Tests for paired PDF and Supernote `.pdf.mark` rendering."""

from __future__ import annotations

import base64
import json
import struct
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas

import supernote.server.utils.pdf_mark as pdf_mark
from supernote.notebook.fileformat import Notebook
from supernote.notebook.parser import parse_metadata
from supernote.server.utils.pdf_mark import (
    _draw_highlight_annotations,
    _white_to_alpha,
    merge_pdf_marked_document,
    pdf_mark_page_identities,
    render_pdf_marked_page,
)

MARK_PATH = Path("tests/testdata/nelinory/A5X_TestNote.pdf.mark")


def _make_pdf() -> bytes:
    output = BytesIO()
    canvas = Canvas(output, pagesize=(612, 792))
    canvas.drawString(72, 720, "Selectable original PDF text")
    canvas.showPage()
    canvas.drawString(72, 720, "Second page text")
    canvas.save()
    return output.getvalue()


def test_render_pdf_marked_page_returns_composite_png(tmp_path: Path) -> None:
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(_make_pdf())

    image_bytes = render_pdf_marked_page(pdf_path, MARK_PATH, 0, max_dimension=512)

    with Image.open(BytesIO(image_bytes)) as image:
        assert image.format == "PNG"
        assert max(image.size) <= 512
        assert image.getbbox() is not None


def test_merge_keeps_source_pdf_text_selectable(tmp_path: Path) -> None:
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(_make_pdf())

    merged = PdfReader(
        BytesIO(merge_pdf_marked_document(pdf_path, MARK_PATH, max_dimension=512))
    )

    assert len(merged.pages) == 2
    assert "Selectable original PDF text" in merged.pages[0].extract_text()
    assert "Second page text" in merged.pages[1].extract_text()


def test_pdf_page_identities_change_when_either_source_revision_changes(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(_make_pdf())

    original = pdf_mark_page_identities(pdf_path, pdf_md5="pdf-a", mark_md5="mark-a")
    changed_mark = pdf_mark_page_identities(
        pdf_path, pdf_md5="pdf-a", mark_md5="mark-b"
    )
    changed_pdf = pdf_mark_page_identities(pdf_path, pdf_md5="pdf-b", mark_md5="mark-a")

    assert [page_id for page_id, _ in original] == ["pdf1", "pdf2"]
    assert original != changed_mark
    assert original != changed_pdf


def test_highlight_and_underline_annotations_render_on_overlay() -> None:
    overlay = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    _draw_highlight_annotations(
        ImageDraw.Draw(overlay, "RGBA"),
        (
            {
                "annotationType": 0,
                "colorType": 0,
                "mupdfRectList": [{"x0": 10, "x1": 40, "y0": 20, "y1": 30}],
            },
            {
                "annotationType": 1,
                "colorType": 4,
                "mupdfRectList": [{"x0": 50, "x1": 80, "y0": 40, "y1": 50}],
            },
        ),
        100,
        100,
        (0, 0),
        1,
    )

    assert overlay.getpixel((20, 25)) == (255, 230, 0, 105)
    assert overlay.getpixel((60, 50)) == (255, 0, 0, 220)


def test_render_decodes_highlight_info_from_mark_file(tmp_path: Path) -> None:
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(_make_pdf())

    metadata = pdf_mark._read_mark_metadata(MARK_PATH)
    mark_bytes = MARK_PATH.read_bytes()
    encoded_annotations = base64.b64encode(
        json.dumps(
            {
                "0": [
                    {
                        "annotationType": 0,
                        "colorType": 0,
                        "mupdfRectList": [{"x0": 300, "x1": 450, "y0": 200, "y1": 230}],
                    }
                ]
            }
        ).encode()
    )
    mark_path = tmp_path / "source.pdf.mark"
    mark_path.write_bytes(
        mark_bytes + struct.pack("<I", len(encoded_annotations)) + encoded_annotations
    )
    metadata.header.highlight_info = str(len(mark_bytes))

    with patch.object(pdf_mark, "_read_mark_metadata", return_value=metadata):
        image_bytes = render_pdf_marked_page(pdf_path, mark_path, 0, max_dimension=512)

    with Image.open(BytesIO(image_bytes)).convert("RGB") as image:
        scale = image.height / 816
        assert image.getpixel((round(375 * scale), round(227 * scale))) == (
            255,
            245,
            150,
        )
        assert image.getpixel((round(250 * scale), round(227 * scale))) == (
            255,
            255,
            255,
        )


def test_gray_ink_overlay_preserves_marker_tone() -> None:
    gray_ink = Image.new("RGB", (1, 1), (127, 127, 127))
    overlay = _white_to_alpha(gray_ink, (1, 1))

    composite = Image.alpha_composite(Image.new("RGBA", (1, 1), "white"), overlay)

    assert composite.getpixel((0, 0)) == (127, 127, 127, 255)


def _load_mark_notebook(mark_path: Path) -> Notebook:
    with open(mark_path, "rb") as stream:
        return Notebook(parse_metadata(stream, policy="loose"))


def test_mark_page_index_prefers_explicit_source_page() -> None:
    notebook = _load_mark_notebook(MARK_PATH)
    # Explicit PAGE1/PAGE2 -> direct mapping, first PDF page to mark page 0.
    assert pdf_mark._mark_page_index(notebook, 0) == 0
    assert pdf_mark._mark_page_index(notebook, 1) == 1


def test_mark_page_index_falls_back_when_source_page_missing() -> None:
    """When a `.mark` page omits `sourcePage`, map by position (page_index + 1)."""
    notebook = _load_mark_notebook(MARK_PATH)
    for page in notebook.pages:
        page._document_page = None
    # Both pages now lack document_page: positional fallback maps PDF page i -> mark page i.
    assert pdf_mark._mark_page_index(notebook, 0) == 0
    assert pdf_mark._mark_page_index(notebook, 1) == 1
    # Out of range still returns None.
    assert pdf_mark._mark_page_index(notebook, 2) is None


def _count_ink_in_band(
    image: Image.Image, y_fraction_start: float, y_fraction_end: float
) -> int:
    """Count non-white pixels in a horizontal band of the image."""
    y0 = int(image.height * y_fraction_start)
    y1 = int(image.height * y_fraction_end)
    count = 0
    for y in range(y0, y1):
        for x in range(0, image.width, 2):
            px = image.getpixel((x, y))
            if px != (255, 255, 255):
                count += 1
    return count


def test_missing_source_page_annotations_are_not_dropped(tmp_path: Path) -> None:
    """Annotations land on the correct PDF page even when `sourcePage` is omitted.

    The A5X fixture page 0 has the '★ Testing annotations' label near the top
    (~y=55–85 out of 792pt) and a large bracket + 'important!' stroke near the
    center (~y=340–370).  With the footer page_addresses cleared, _mark_page_index
    must fall back to the positional match so both are still rendered.
    """
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(_make_pdf())
    meta = pdf_mark._read_mark_metadata(MARK_PATH)
    meta.footer.page_addresses = {}
    with patch.object(pdf_mark, "_read_mark_metadata", return_value=meta):
        rendered = Image.open(
            BytesIO(render_pdf_marked_page(pdf_path, MARK_PATH, 0, max_dimension=512))
        ).convert("RGB")
    # '★ Testing annotations' ink cluster sits at ~11–16 % down the render.
    assert _count_ink_in_band(rendered, 0.10, 0.17) > 50, (
        "'★ Testing annotations' ink is missing"
    )
    # 'important!' bracket + stroke sits at ~64–74 % down the render.
    assert _count_ink_in_band(rendered, 0.64, 0.74) > 20, (
        "'important!' annotation is missing"
    )


def _make_rotated_pdf(rotation: int) -> bytes:
    output = BytesIO()
    canvas = Canvas(output, pagesize=(612, 792))
    canvas.setPageRotation(rotation)
    canvas.drawString(72, 720, "Rotated PDF text")
    canvas.showPage()
    canvas.save()
    return output.getvalue()


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_merge_keeps_text_on_rotated_pages(tmp_path: Path, rotation: int) -> None:
    """`merge_pdf_marked_document` preserves selectable text across /Rotate values."""
    pdf_path = tmp_path / "rotated.pdf"
    pdf_path.write_bytes(_make_rotated_pdf(rotation))

    merged = PdfReader(
        BytesIO(merge_pdf_marked_document(pdf_path, MARK_PATH, max_dimension=512))
    )
    assert len(merged.pages) == 1
    # Text must remain extractable regardless of the page /Rotate value.
    assert "Rotated PDF text" in merged.pages[0].extract_text()


def test_merge_rotated_page_overlay_covers_visible_area(tmp_path: Path) -> None:
    """On a 90-degree page, the mark overlay still lands inside the rendered page.

    The '★ Testing annotations' label should still appear in the top band of the
    rendered output even with /Rotate 90.
    """
    pdf_path = tmp_path / "rotated90.pdf"
    pdf_path.write_bytes(_make_rotated_pdf(90))
    rendered = Image.open(
        BytesIO(render_pdf_marked_page(pdf_path, MARK_PATH, 0, max_dimension=512))
    ).convert("RGB")
    # Some ink must exist somewhere in the render (annotation not clipped away).
    assert (
        _count_ink_in_band(rendered, 0.0, 0.5) > 20
        or _count_ink_in_band(rendered, 0.5, 1.0) > 20
    ), "no annotation ink found on the rotated page"


def test_letterbox_computes_offset_for_non_4_3_pdf() -> None:
    """A 16:9 PDF is letterboxed inside the 3:4 Supernote canvas with a centered offset."""
    notebook = _load_mark_notebook(MARK_PATH)
    # 16:9 landscape page (wider than the 3:4 canvas).
    canvas_points, page_offset, _ = pdf_mark._canvas_geometry(
        1280, 720, notebook, 0, max_dimension=1024
    )
    canvas_w, canvas_h = canvas_points
    # The canvas snaps to the mark's 3:4 aspect and is taller than the page.
    assert canvas_h > canvas_w
    assert canvas_h > 720, "canvas should be letterboxed taller than the 16:9 page"
    # The page is centered: horizontal offset is zero, vertical offset pushes it down.
    assert page_offset[0] == 0
    assert page_offset[1] > 0, "16:9 page must be offset within the 3:4 canvas"
    # The offset is exactly the half-margin: (canvas - page) / 2.
    assert page_offset[1] == (canvas_h - 720) / 2


def test_near_4_3_page_has_no_letterbox_offset() -> None:
    """A ~3:4 page fills the mark canvas with negligible letterbox margin."""
    notebook = _load_mark_notebook(MARK_PATH)
    _, page_offset, _ = pdf_mark._canvas_geometry(
        612, 792, notebook, 0, max_dimension=1024
    )
    # 612x792 is close to 3:4, so there is no horizontal letterbox margin.
    assert page_offset[0] == 0
    assert page_offset[1] < 40, "a near-3:4 page should not be meaningfully offset"


BAD_JULIE_PDF = Path("tests/testdata/bad_julie/test-document.pdf")
BAD_JULIE_MARK = Path("tests/testdata/bad_julie/test-document.pdf.mark")


def test_inserted_image_in_mark_renders() -> None:
    """A `.pdf.mark` with handwritten annotations renders over its matched base PDF.

    The bad_julie fixture pair (test-document.pdf + .pdf.mark) carries real
    annotations: a gray highlight bar, an "↑ important" arrow, and the
    handwritten "Woe point!" scribble.  The composite must show both the
    original PDF text and the annotation ink.
    """
    rendered = Image.open(
        BytesIO(
            render_pdf_marked_page(BAD_JULIE_PDF, BAD_JULIE_MARK, 0, max_dimension=512)
        )
    ).convert("RGB")
    # Original PDF text ("This is an attempt to test...") is near the top.
    assert _count_ink_in_band(rendered, 0.08, 0.20) > 20, (
        "original PDF text is missing from the composite"
    )
    # The gray highlight bar / "↑ important" annotation sits in the middle.
    assert _count_ink_in_band(rendered, 0.38, 0.46) > 10, (
        "inserted annotation (highlight/arrow) is missing"
    )
    # The "Woe point!" handwritten scribble is in the lower half.
    assert _count_ink_in_band(rendered, 0.50, 0.63) > 10, (
        "handwritten 'Woe point!' annotation is missing"
    )


def test_bad_julie_merged_pdf_preserves_text() -> None:
    """Merging the bad_julie pair keeps the original PDF text selectable."""
    merged = PdfReader(
        BytesIO(
            merge_pdf_marked_document(BAD_JULIE_PDF, BAD_JULIE_MARK, max_dimension=512)
        )
    )
    assert len(merged.pages) == 1
    text = merged.pages[0].extract_text()
    assert "test" in text.lower(), "original PDF text was lost in the merged output"


def test_highlight_band_is_light_tint_over_white(tmp_path: Path) -> None:
    """A semitransparent highlight reads as a light tint over a blank page."""
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(_make_pdf())
    mark_bytes = MARK_PATH.read_bytes()
    encoded = base64.b64encode(
        json.dumps(
            {
                "0": [
                    {
                        "annotationType": 0,
                        "colorType": 0,
                        # Band in the blank lower half of the page (text sits at y~72).
                        "mupdfRectList": [{"x0": 60, "x1": 560, "y0": 400, "y1": 460}],
                    }
                ]
            }
        ).encode()
    )
    metadata = pdf_mark._read_mark_metadata(MARK_PATH)
    metadata.header.highlight_info = str(len(mark_bytes))
    mark_path = tmp_path / "highlight.pdf.mark"
    mark_path.write_bytes(mark_bytes + struct.pack("<I", len(encoded)) + encoded)

    # Disable the fixture's real ink so only the injected highlight band is drawn.
    with (
        patch.object(pdf_mark, "_read_mark_metadata", return_value=metadata),
        patch.object(
            pdf_mark,
            "_white_to_alpha",
            side_effect=lambda img, size: Image.new("RGBA", size, (0, 0, 0, 0)),
        ),
    ):
        rendered = Image.open(
            BytesIO(render_pdf_marked_page(pdf_path, mark_path, 0, max_dimension=512))
        ).convert("RGB")

    # Center of the band: yellow tint over white -> high R/G, lowered blue.
    cy = int(430 / 792 * rendered.height)
    pixel = rendered.getpixel((rendered.width // 2, cy))
    assert isinstance(pixel, tuple)
    assert pixel[0] > pixel[2] and pixel[1] > pixel[2], (
        f"expected a yellowish tint in the band: {pixel}"
    )
    # A semitransparent highlight over white is a light tint, not the solid (255,230,0).
    assert pixel[0] >= 255 and pixel[1] >= 230, (
        f"highlight occluded the page too strongly: {pixel}"
    )
    # A point just outside the band (still blank page) stays plain white.
    outside = rendered.getpixel((rendered.width // 2, int(500 / 792 * rendered.height)))
    assert outside == (255, 255, 255), "area outside the highlight must stay white"
