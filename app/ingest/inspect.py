from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from app.ingest.parse import parse_pdf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect PaperTrail PDF sections.")
    parser.add_argument("pdf", type=Path, help="path to a PDF file")
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=240,
        help="number of text characters to print for each section",
    )
    parser.add_argument(
        "--use-pymupdf4llm",
        action="store_true",
        help="try optional Markdown heading detection in addition to font heuristics",
    )
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    parsed = parse_pdf(args.pdf, use_markdown_headings=args.use_pymupdf4llm)

    print(f"source: {parsed.source}")
    print(f"pages: {parsed.page_count}")
    if parsed.low_text_pages:
        print(f"low-text pages: {', '.join(map(str, parsed.low_text_pages))}")
    else:
        print("low-text pages: none")

    for section in parsed.sections:
        preview = section.text[: args.preview_chars].replace("\n", " ")
        print(f"\n[{section.page_start}-{section.page_end}] {section.title}")
        print(preview)


if __name__ == "__main__":
    main()

