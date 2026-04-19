
"""
query_parser.py

Rule-based parsing for queries like:
- "show me a Table 2"
- "show Image 3"
- "show Figure 4"
- "summarize table 2"
- "summaries this image 3" (typo-friendly)
- "summarize page 3"
- "summarize paragraph 2 on page 3"

This parser is intentionally deterministic (no LLM).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# Intents
INTENT_QA = "qa"
INTENT_SHOW_ALL_TABLES = "show_all_tables"
INTENT_SHOW_ALL_IMAGES = "show_all_images"
INTENT_SHOW_TABLE = "show_table"
INTENT_SHOW_IMAGE = "show_image"
INTENT_SUMMARY_TABLE = "summary_table"
INTENT_SUMMARY_IMAGE = "summary_image"
INTENT_SUMMARY_PAGE = "summary_page"
INTENT_SUMMARY_PARAGRAPH = "summary_paragraph"

# Patterns
_SHOW_ALL_TABLES_PAT = re.compile(r"\b(show|list|display)\s+(all\s+)?tables\b|\ball\s+tables\b", re.IGNORECASE)
_SHOW_ALL_IMAGES_PAT = re.compile(r"\b(show|list|display)\s+(all\s+)?(images|figures|pictures)\b|\ball\s+(images|figures)\b", re.IGNORECASE)

# "Exhibit 3" is intentionally accepted by BOTH table and image patterns because PDFs vary.
_TABLE_REF_PAT = re.compile(r"\b(table|tab\.?|tbl\.?|data\s*table|datatable|exhibit)\s*#?\s*(\d+)\b", re.IGNORECASE)
_IMAGE_REF_PAT = re.compile(r"\b(image|figure|fig\.?|photo|picture|diagram|chart|graph|plot|plate|illustration|exhibit)\s*#?\s*(\d+)\b", re.IGNORECASE)

_PAGE_PAT = re.compile(r"\b(?:page|pg)\s*(?:number\s*)?(\d+)\b", re.IGNORECASE)
_PARA_PAT = re.compile(r"\b(?:paragraph|para)\s*(\d+)\b", re.IGNORECASE)

_SUMMARY_WORDS_PAT = re.compile(r"\b(summarize|summarise|summary|summaries)\b", re.IGNORECASE)


@dataclass
class ParsedQuery:
    intent: str = INTENT_QA
    table_number: Optional[int] = None
    image_number: Optional[int] = None
    page_number: Optional[int] = None
    paragraph_number: Optional[int] = None
    wants_summary: bool = False


def _safe_int(s: Optional[str]) -> Optional[int]:
    if not s:
        return None
    try:
        return int(s)
    except Exception:
        return None


def parse_query(q: str) -> ParsedQuery:
    q = q or ""
    wants_summary = bool(_SUMMARY_WORDS_PAT.search(q))

    # Show all
    if _SHOW_ALL_TABLES_PAT.search(q):
        return ParsedQuery(intent=INTENT_SHOW_ALL_TABLES, wants_summary=wants_summary)
    if _SHOW_ALL_IMAGES_PAT.search(q):
        return ParsedQuery(intent=INTENT_SHOW_ALL_IMAGES, wants_summary=wants_summary)

    # Extract refs
    tmatch = _TABLE_REF_PAT.search(q)
    imatch = _IMAGE_REF_PAT.search(q)

    table_no = _safe_int(tmatch.group(2)) if tmatch else None
    image_no = _safe_int(imatch.group(2)) if imatch else None

    page_match = _PAGE_PAT.search(q)
    para_match = _PARA_PAT.search(q)

    page_no = _safe_int(page_match.group(1)) if page_match else None
    para_no = _safe_int(para_match.group(1)) if para_match else None

    # Summaries
    if wants_summary:
        # Prefer explicit object refs over page refs
        if table_no is not None:
            return ParsedQuery(intent=INTENT_SUMMARY_TABLE, table_number=table_no, wants_summary=True)
        if image_no is not None:
            return ParsedQuery(intent=INTENT_SUMMARY_IMAGE, image_number=image_no, wants_summary=True)
        if page_no is not None and para_no is not None:
            return ParsedQuery(intent=INTENT_SUMMARY_PARAGRAPH, page_number=page_no, paragraph_number=para_no, wants_summary=True)
        if page_no is not None:
            return ParsedQuery(intent=INTENT_SUMMARY_PAGE, page_number=page_no, wants_summary=True)

    # Direct show (no summary)
    if table_no is not None:
        return ParsedQuery(intent=INTENT_SHOW_TABLE, table_number=table_no, page_number=page_no, wants_summary=wants_summary)
    if image_no is not None:
        return ParsedQuery(intent=INTENT_SHOW_IMAGE, image_number=image_no, page_number=page_no, wants_summary=wants_summary)

    # Default QA, keep refs if present
    return ParsedQuery(
        intent=INTENT_QA,
        table_number=table_no,
        image_number=image_no,
        page_number=page_no,
        paragraph_number=para_no,
        wants_summary=wants_summary
    )
