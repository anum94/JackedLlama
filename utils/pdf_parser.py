"""Extraction of text, tables and table-of-contents data from PDF manuals."""

import re
from functools import cached_property
from typing import TypedDict

import pdfplumber

# Words that, when they appear near the top of a page, mark it as a TOC page.
DEFAULT_TOC_KEYWORDS = ("table of contents", "contents", "index")

# How many leading lines of a page are inspected for the TOC keywords.
HEADER_LINES_TO_CHECK = 5

# "Chapter 1 ......... 5" — a page with several of these is a TOC page even
# when none of the keywords are present.
DOT_LEADER_PATTERN = re.compile(r"\.{3,}\s*\d+")
MIN_DOT_LEADERS_PER_PAGE = 3

# A single TOC entry: the title, dot leaders, then the page number.
TOC_ENTRY_PATTERN = re.compile(r"([^\n\.]+?)\.{2,}\s*(\d+)")

# Pages assumed to belong to the final TOC entry when the PDF length is unknown.
DEFAULT_TRAILING_PAGES = 5


class ParsedPage(TypedDict):
    """One page of a PDF, as returned by :attr:`PdfParser.pages`."""

    page_number: int  # 1-based
    text_content: str
    tables: list[list[list[str | None]]]
    char_count: int


class PdfParser:
    """Parses one PDF file into pages and a page-indexed table of contents.

    Both :attr:`pages` and :attr:`table_of_contents` are computed on first
    access and cached, so a parser can be passed around and queried freely::

        parser = PdfParser("owner_manual.pdf")
        for title, page_numbers in parser.table_of_contents.items():
            ...
    """

    def __init__(
        self,
        pdf_path: str,
        max_toc_pages_to_scan: int = 15,
        toc_keywords: tuple[str, ...] = DEFAULT_TOC_KEYWORDS,
    ):
        """
        :param pdf_path: Path to the target PDF file.
        :param max_toc_pages_to_scan: How many initial pages to check for a TOC.
        :param toc_keywords: Keywords that trigger TOC detection.
        """
        self.pdf_path = pdf_path
        self.max_toc_pages_to_scan = max_toc_pages_to_scan
        self.toc_keywords = toc_keywords

    # --- Page text and tables -------------------------------------------------

    @cached_property
    def pages(self) -> list[ParsedPage]:
        """The text and tables of every page, in document order."""
        with pdfplumber.open(self.pdf_path) as pdf:
            return [
                self._parse_page(page, page_number)
                for page_number, page in enumerate(pdf.pages, start=1)
            ]

    @staticmethod
    def _parse_page(page: pdfplumber.page.Page, page_number: int) -> ParsedPage:
        """Extract the text and tables of a single page."""
        # `layout=True` keeps the on-page spacing, which carries structure.
        text = page.extract_text(layout=True) or ""

        return {
            "page_number": page_number,
            "text_content": text,
            "tables": page.extract_tables(),
            "char_count": len(text),
        }

    # --- Table of contents ----------------------------------------------------

    @cached_property
    def table_of_contents(self) -> dict[str, list[int]]:
        """Mapping of TOC titles to the pages they cover, ordered by start page.

        Empty if no table of contents was found in the scanned pages.
        """
        toc_pages = self._find_toc_pages()

        if not toc_pages:
            return {}

        print(f"Found TOC on Page(s): {list(toc_pages)}\n")

        entries: dict[str, int] = {}
        for toc_text in toc_pages.values():
            entries.update(self._parse_toc_entries(toc_text))

        entries = dict(sorted(entries.items(), key=lambda item: item[1]))

        return self.expand_page_ranges(entries)

    def _find_toc_pages(self) -> dict[int, str]:
        """Map 1-based page numbers of TOC pages to their extracted text."""
        with pdfplumber.open(self.pdf_path) as pdf:
            scan_limit = min(self.max_toc_pages_to_scan, len(pdf.pages))

            toc_pages = {}
            for page_number, page in enumerate(pdf.pages[:scan_limit], start=1):
                text = page.extract_text()

                if text and self._looks_like_toc_page(text):
                    toc_pages[page_number] = text

        return toc_pages

    def _looks_like_toc_page(self, text: str) -> bool:
        """Return True if `text` reads like a table-of-contents page."""
        header = "\n".join(text.lower().splitlines()[:HEADER_LINES_TO_CHECK])

        has_keyword = any(keyword in header for keyword in self.toc_keywords)
        has_dot_leaders = (
            len(DOT_LEADER_PATTERN.findall(text)) >= MIN_DOT_LEADERS_PER_PAGE
        )

        return has_keyword or has_dot_leaders

    @staticmethod
    def _parse_toc_entries(toc_text: str) -> dict[str, int]:
        """Extract `{title: start_page}` pairs from the text of a TOC page."""
        return {
            title.strip(): int(page)
            for title, page in TOC_ENTRY_PATTERN.findall(toc_text)
        }

    @staticmethod
    def expand_page_ranges(
        toc_data: dict[str, int], max_pdf_pages: int | None = None
    ) -> dict[str, list[int]]:
        """Turn `{title: start_page}` into `{title: [pages covered by title]}`.

        Each entry is assumed to run until the next entry starts. The last entry
        runs to `max_pdf_pages`, or `DEFAULT_TRAILING_PAGES` past its start when
        the PDF length is not known.

        :param toc_data: Mapping of TOC titles to their 1-based start page.
        :param max_pdf_pages: Total number of pages in the PDF, if known.
        :return: Mapping of TOC titles to the list of pages they cover.
        """
        entries = sorted(toc_data.items(), key=lambda item: item[1])

        expanded_toc = {}
        for index, (title, start_page) in enumerate(entries):
            is_last_entry = index + 1 == len(entries)

            if is_last_entry:
                end_page = max_pdf_pages or start_page + DEFAULT_TRAILING_PAGES
            else:
                next_start_page = entries[index + 1][1]
                # Two titles can share a start page (e.g. "Introduction" and
                # "What to do if" both starting on page 5), so never step below
                # it.
                end_page = max(next_start_page - 1, start_page)

            # NOTE: `end_page + 2` deliberately reproduces the original
            # behaviour, which includes one page beyond `end_page` in every
            # range.
            expanded_toc[title] = list(range(start_page, end_page + 2))

        return expanded_toc
