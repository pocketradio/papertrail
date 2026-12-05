from __future__ import annotations

import contextlib
import io
import logging
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError as exc:  # pragma: no cover - exercised when dependencies are missing
        raise RuntimeError("PyMuPDF is required to parse PDFs. Install the project dependencies.") from exc


LOGGER = logging.getLogger(__name__)

_REFERENCE_HEADINGS = {
    "bibliography",
    "references",
    "reference",
    "works cited",
}
_FRONT_MATTER_HEADINGS = {"abstract", "contents"}
_HEADING_NUMBER = re.compile(
    r"^(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+(?=[A-Za-z])\S",
)
_SECTION_NUMBER = re.compile(r"\b\d+(?:\.\d+)*\b")


@dataclass(frozen=True)
class TextBlock:
    page_number: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float
    bold: bool


@dataclass(frozen=True)
class Section:
    title: str
    page_start: int
    page_end: int
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    source: str
    page_count: int
    sections: tuple[Section, ...]
    low_text_pages: tuple[int, ...]


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def normalize_heading(text: str) -> str:
    text = normalize_text(text).lower()
    text = re.sub(r"^[\divx]+(?:\.\d+)*[.)]?\s+", "", text)
    return text.strip(" .:-")


def is_reference_heading(text: str) -> bool:
    return normalize_heading(text) in _REFERENCE_HEADINGS


def order_blocks(
    blocks: Iterable[TextBlock],
    page_widths: Mapping[int, float],
) -> list[TextBlock]:
    def sort_key(block: TextBlock) -> tuple[int, int, float, float]:
        midpoint = page_widths.get(block.page_number, block.x1)
        column = 0 if block.x0 < midpoint / 2 else 1
        return block.page_number, column, block.y0, block.x0

    return sorted(blocks, key=sort_key)


def repeated_margin_text(blocks: Iterable[TextBlock], page_heights: Mapping[int, float]) -> set[str]:
    page_count = len(page_heights)
    if page_count < 2:
        return set()

    counts: Counter[str] = Counter()
    for block in blocks:
        page_height = page_heights.get(block.page_number, block.y1)
        near_margin = block.y0 <= page_height * 0.1 or block.y1 >= page_height * 0.9
        if near_margin:
            normalized = normalize_text(block.text).lower()
            if normalized:
                counts[normalized] += 1

    minimum_occurrences = max(2, (page_count + 1) // 2)
    return {text for text, count in counts.items() if count >= minimum_occurrences}


def remove_repeated_margin_text(
    blocks: Iterable[TextBlock],
    repeated_text: set[str],
) -> list[TextBlock]:
    return [
        block
        for block in blocks
        if normalize_text(block.text).lower() not in repeated_text
    ]


def looks_like_heading(
    block: TextBlock,
    median_font_size: float,
    markdown_headings: set[str],
) -> bool:
    text = normalize_text(block.text)
    if not text or len(text) > 180 or "\n" in text:
        return False
    if text.lower().startswith(("arxiv:", "doi:")):
        return False
    if text.lower() in markdown_headings:
        return True
    if _HEADING_NUMBER.match(text):
        if re.search(r"\s\d+$", text) or len(_SECTION_NUMBER.findall(text)) > 1:
            return False
        return block.bold or block.font_size >= median_font_size * 1.08
    if text[0].isdigit():
        return False
    if not text[0].isupper():
        return False

    word_count = len(text.split())
    if word_count > 14:
        return False

    return block.font_size >= median_font_size * 1.15


def build_sections(
    blocks: Sequence[TextBlock],
    page_count: int,
    markdown_headings: set[str] | None = None,
) -> tuple[Section, ...]:
    if not blocks:
        return ()

    markdown_headings = {normalize_text(item).lower() for item in (markdown_headings or set())}
    font_sizes = [block.font_size for block in blocks if block.font_size > 0]
    median_font_size = statistics.median(font_sizes) if font_sizes else 10.0

    sections: list[Section] = []
    current_title = "Front matter"
    current_start = blocks[0].page_number
    current_parts: list[str] = []
    current_end = current_start

    for block in blocks:
        text = normalize_text(block.text)
        if not text:
            continue

        if looks_like_heading(block, median_font_size, markdown_headings):
            if is_reference_heading(text):
                break
            if current_title == "Front matter":
                normalized_heading = normalize_heading(text)
                if not _HEADING_NUMBER.match(text) and normalized_heading not in _FRONT_MATTER_HEADINGS:
                    current_parts.append(text)
                    current_end = block.page_number
                    continue
            if current_parts or current_title != "Front matter":
                sections.append(
                    Section(
                        title=current_title,
                        page_start=current_start,
                        page_end=current_end,
                        text=" ".join(current_parts),
                    )
                )
            current_title = text
            current_start = block.page_number
            current_end = block.page_number
            current_parts = []
            continue

        current_parts.append(text)
        current_end = block.page_number

    if current_parts or current_title != "Front matter":
        sections.append(
            Section(
                title=current_title,
                page_start=current_start,
                page_end=min(current_end, page_count),
                text=" ".join(current_parts),
            )
        )

    return tuple(sections)


def _extract_blocks(document: Any) -> tuple[list[TextBlock], dict[int, float], dict[int, float], dict[int, int]]:
    blocks: list[TextBlock] = []
    page_widths: dict[int, float] = {}
    page_heights: dict[int, float] = {}
    page_text_lengths: dict[int, int] = {}

    for page_index, page in enumerate(document):
        page_number = page_index + 1
        page_widths[page_number] = page.rect.width
        page_heights[page_number] = page.rect.height
        page_blocks = page.get_text("dict").get("blocks", [])
        page_text: list[str] = []

        for raw_block in page_blocks:
            if raw_block.get("type") != 0:
                continue

            spans = [
                span
                for line in raw_block.get("lines", [])
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            ]
            if not spans:
                continue

            text = normalize_text(" ".join(span["text"] for span in spans))
            page_text.append(text)
            x0, y0, x1, y1 = raw_block["bbox"]
            font_size = max(float(span.get("size", 0)) for span in spans)
            bold = any(int(span.get("flags", 0)) & 16 for span in spans)
            blocks.append(
                TextBlock(
                    page_number=page_number,
                    text=text,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    font_size=font_size,
                    bold=bold,
                )
            )

        page_text_lengths[page_number] = len(normalize_text(" ".join(page_text)))

    return blocks, page_widths, page_heights, page_text_lengths


def _markdown_headings(path: Path) -> set[str]:
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            import pymupdf4llm
            document = fitz.open(path)
            page_chunks = pymupdf4llm.to_markdown(document, page_chunks=True)
        document.close()
    except ImportError:
        return set()
    except Exception:  # pragma: no cover - depends on optional parser versions
        LOGGER.warning("pymupdf4llm heading detection failed; using font heuristics", exc_info=True)
        return set()

    headings: set[str] = set()
    for page_chunk in page_chunks:
        for line in str(page_chunk.get("text", "")).splitlines():
            if line.lstrip().startswith("#"):
                heading = normalize_text(line.lstrip("# "))
                if heading:
                    headings.add(heading.lower())
    return headings


def parse_pdf(
    path: str | Path,
    low_text_threshold: int = 100,
    use_markdown_headings: bool = False,
) -> ParsedDocument:
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    document = fitz.open(pdf_path)
    try:
        blocks, page_widths, page_heights, page_text_lengths = _extract_blocks(document)
        repeated_text = repeated_margin_text(blocks, page_heights)
        filtered_blocks = remove_repeated_margin_text(blocks, repeated_text)
        ordered_blocks = order_blocks(filtered_blocks, page_widths)
        low_text_pages = tuple(
            page_number
            for page_number, text_length in page_text_lengths.items()
            if text_length < low_text_threshold
        )
        for page_number in low_text_pages:
            LOGGER.warning("page %s has only %s characters of text", page_number, page_text_lengths[page_number])

        markdown_headings = _markdown_headings(pdf_path) if use_markdown_headings else set()
        sections = build_sections(
            ordered_blocks,
            page_count=document.page_count,
            markdown_headings=markdown_headings,
        )
        return ParsedDocument(
            source=str(pdf_path),
            page_count=document.page_count,
            sections=sections,
            low_text_pages=low_text_pages,
        )
    finally:
        document.close()

