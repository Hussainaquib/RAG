
"""
pdf_ingest.py

PDF ingestion utilities for a multimodal (Text + Tables + Images) RAG pipeline.

Key design goals:
- No Ghostscript dependency (NO Camelot).
- Deterministic IDs for tables and images (Table 1..N, Image 1..M).
- Best-effort caption detection for common nomenclatures:
  Table / Tab. / Tbl. / Figure / Fig. / Image / Chart / Diagram / Graph / Plate / Exhibit / Illustration
- Page-number provenance everywhere.
"""

from __future__ import annotations

import os
import re
import json
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Iterable

import numpy as np
import pandas as pd

import fitz  # PyMuPDF
import pdfplumber
from PIL import Image


# ----------------------------
# Dataclasses
# ----------------------------

@dataclass
class CaptionCandidate:
    kind: str                 # "table" or "figure"
    text: str
    number: Optional[int]
    bbox: Optional[Tuple[float, float, float, float]]  # (x0, y0, x1, y1) in PDF points

@dataclass
class TextChunk:
    id: str
    page: int
    content: str

@dataclass
class TableAsset:
    id: str
    index: int               # 1-based index in *this app* ordering
    page: int
    caption: str
    doc_number: Optional[int]  # number parsed from caption, if any
    df: pd.DataFrame
    fingerprint: str
    bbox: Optional[Tuple[float, float, float, float]]
    snapshot_path: Optional[str]

@dataclass
class ImageAsset:
    id: str
    index: int               # 1-based index in *this app* ordering
    page: int
    caption: str
    doc_number: Optional[int]
    path: str
    bbox: Optional[Tuple[float, float, float, float]]

@dataclass
class PDFBundle:
    pdf_path: str
    pdf_hash: str
    page_text: Dict[int, str]          # full text per page
    text_chunks: List[TextChunk]
    tables: List[TableAsset]
    images: List[ImageAsset]


# ----------------------------
# General utilities
# ----------------------------

_TABLE_WORDS = [
    "table", "tab", "tab.", "tbl", "tbl.", "appendix table", "appendix-table", "data table", "datatable", "exhibit"
]
_FIGURE_WORDS = [
    "figure", "fig", "fig.", "image", "photo", "picture", "diagram", "chart", "graph", "plot", "plate",
    "illustration", "exhibit"
]

# Common caption line starters, case-insensitive.
_TABLE_RE = re.compile(
    r"^(?:table|tab\.?|tbl\.?|appendix\s*table|data\s*table|datatable|exhibit)\s*"
    r"(?:no\.?|number|#)?\s*([0-9]+)?\s*(?:[:.\-–—]\s*)?(.*)$",
    re.IGNORECASE
)
_FIGURE_RE = re.compile(
    r"^(?:figure|fig\.?|image|photo|picture|diagram|chart|graph|plot|plate|illustration|exhibit)\s*"
    r"(?:no\.?|number|#)?\s*([0-9]+)?\s*(?:[:.\-–—]\s*)?(.*)$",
    re.IGNORECASE
)

_PAGE_RE = re.compile(r"\b(?:page|pg)\s*(?:number\s*)?(\d+)\b", re.IGNORECASE)

def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "")).strip()

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + int(chunk_size))
        chunks.append(text[i:j])
        if j >= n:
            break
        i = max(0, j - int(overlap))
    return chunks

def df_fingerprint(df: pd.DataFrame) -> str:
    """
    A reasonably stable fingerprint to dedupe tables.
    """
    try:
        norm = df.fillna("").astype(str).applymap(lambda s: re.sub(r"\s+", " ", s).strip())
        payload = norm.to_csv(index=False)
    except Exception:
        payload = str(df)
    return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()

def _bbox_distance_above(target_bbox: Tuple[float, float, float, float], candidate_bbox: Tuple[float, float, float, float]) -> float:
    """
    Distance from candidate (caption) to target (table/image), preferring captions above.
    If candidate is above, distance = target.y0 - candidate.y1.
    If candidate is below, distance = large penalty + (candidate.y0 - target.y1).
    """
    _, ty0, _, ty1 = target_bbox
    _, cy0, _, cy1 = candidate_bbox
    if cy1 <= ty0:
        return ty0 - cy1
    # caption below -> penalty
    return 1e6 + max(0.0, cy0 - ty1)

def _bbox_distance_below(target_bbox: Tuple[float, float, float, float], candidate_bbox: Tuple[float, float, float, float]) -> float:
    """
    Distance preferring captions below the target.
    If candidate is below, distance = candidate.y0 - target.y1.
    Else penalty + (target.y0 - candidate.y1)
    """
    _, ty0, _, ty1 = target_bbox
    _, cy0, _, cy1 = candidate_bbox
    if cy0 >= ty1:
        return cy0 - ty1
    return 1e6 + max(0.0, ty0 - cy1)

def _safe_int(x: Optional[str]) -> Optional[int]:
    if not x:
        return None
    try:
        return int(x)
    except Exception:
        return None


# ----------------------------
# Caption extraction (with bbox)
# ----------------------------

def extract_caption_candidates(page: fitz.Page) -> List[CaptionCandidate]:
    """
    Extracts line-level caption candidates (with bboxes) from a page using PyMuPDF text dict.

    Returns a list of CaptionCandidate items (kind in {"table","figure"}).
    Note: "exhibit" lines are included in both kinds by regex.
    """
    out: List[CaptionCandidate] = []
    d = page.get_text("dict") or {}
    blocks = d.get("blocks", []) or []
    for b in blocks:
        if b.get("type") != 0:  # text block
            continue
        for ln in b.get("lines", []) or []:
            spans = ln.get("spans", []) or []
            line_text = "".join([s.get("text", "") for s in spans]).strip()
            if not line_text:
                continue
            bbox = ln.get("bbox") or b.get("bbox")
            bbox_t = tuple(bbox) if bbox else None

            m_t = _TABLE_RE.match(line_text)
            if m_t:
                num = _safe_int(m_t.group(1))
                out.append(CaptionCandidate(kind="table", text=line_text.strip(), number=num, bbox=bbox_t))

            m_f = _FIGURE_RE.match(line_text)
            if m_f:
                num = _safe_int(m_f.group(1))
                out.append(CaptionCandidate(kind="figure", text=line_text.strip(), number=num, bbox=bbox_t))

    # De-dupe identical text lines (keep first)
    seen = set()
    deduped: List[CaptionCandidate] = []
    for c in out:
        key = (c.kind, c.text.lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)
    return deduped


# ----------------------------
# Text extraction
# ----------------------------

def extract_text(pdf_path: str, chunk_size: int, overlap: int) -> Tuple[Dict[int, str], List[TextChunk]]:
    doc = fitz.open(pdf_path)
    page_text: Dict[int, str] = {}
    chunks: List[TextChunk] = []
    for p in range(len(doc)):
        page = doc[p]
        page_num = p + 1
        txt = page.get_text("text") or ""
        page_text[page_num] = txt
        for i, ch in enumerate(chunk_text(txt, chunk_size=chunk_size, overlap=overlap)):
            chunks.append(TextChunk(id=f"text_{page_num}_{i}", page=page_num, content=ch))
    return page_text, chunks


# ----------------------------
# Table extraction (no Ghostscript)
# ----------------------------

def _extract_tables_pymupdf(doc: fitz.Document, page: fitz.Page) -> List[Tuple[pd.DataFrame, Tuple[float, float, float, float]]]:
    """
    Uses PyMuPDF's built-in table detection. Works best on digital PDFs with ruling lines / clear layout.
    Returns list of (df, bbox).
    """
    out: List[Tuple[pd.DataFrame, Tuple[float, float, float, float]]] = []
    try:
        tf = page.find_tables()
        for t in getattr(tf, "tables", []) or []:
            try:
                df = t.to_pandas()
                bbox = tuple(t.bbox) if getattr(t, "bbox", None) is not None else None
                if df is None or df.empty:
                    continue
                out.append((df, bbox))
            except Exception:
                continue
    except Exception:
        return []
    return out

def _extract_tables_pdfplumber(pdf_path: str, page_num: int) -> List[pd.DataFrame]:
    """
    pdfplumber fallback extraction. No bbox info.
    """
    out: List[pd.DataFrame] = []
    with pdfplumber.open(pdf_path) as pdf:
        if page_num < 1 or page_num > len(pdf.pages):
            return []
        page = pdf.pages[page_num - 1]
        try:
            tables = page.extract_tables() or []
        except Exception:
            tables = []

        for t in tables:
            if not t or len(t) < 2:
                continue
            header = t[0]
            rows = t[1:]
            if header and any(h is not None and str(h).strip() for h in header):
                cols = [str(h).strip() if h else f"col_{k}" for k, h in enumerate(header)]
                df = pd.DataFrame(rows, columns=cols)
            else:
                df = pd.DataFrame(t)
            if df.empty:
                continue
            out.append(df)
    return out

def _assign_caption_for_bbox(
    bbox: Optional[Tuple[float, float, float, float]],
    candidates: List[CaptionCandidate],
    preferred: str = "above",
) -> Tuple[str, Optional[int]]:
    """
    Best-effort caption assignment using bbox proximity.
    """
    if not candidates:
        return ("", None)
    if bbox is None:
        # no geometry: return first candidate
        c = candidates[0]
        return (c.text, c.number)

    # only candidates with bbox
    candidates2 = [c for c in candidates if c.bbox is not None]
    if not candidates2:
        c = candidates[0]
        return (c.text, c.number)

    if preferred == "below":
        scored = sorted(candidates2, key=lambda c: _bbox_distance_below(bbox, c.bbox))  # type: ignore[arg-type]
    else:
        scored = sorted(candidates2, key=lambda c: _bbox_distance_above(bbox, c.bbox))  # type: ignore[arg-type]
    best = scored[0]
    return (best.text, best.number)

def extract_tables(
    pdf_path: str,
    out_dir: str,
    method: str = "hybrid",
    snapshot_scale: float = 2.0,
) -> List[TableAsset]:
    """
    Extract tables from the PDF.

    method:
      - "pymupdf": only PyMuPDF find_tables
      - "pdfplumber": only pdfplumber
      - "hybrid": PyMuPDF first; if page has 0 tables, fallback to pdfplumber for that page

    Returns tables with deterministic 1..N indices (sorted by page and vertical position).
    Also creates optional table snapshots (cropped PNG) when bbox is available.
    """
    os.makedirs(out_dir, exist_ok=True)
    snap_dir = os.path.join(out_dir, "table_snaps")
    os.makedirs(snap_dir, exist_ok=True)

    doc = fitz.open(pdf_path)
    raw_tables: List[TableAsset] = []
    tmp: List[Tuple[int, Optional[Tuple[float, float, float, float]], pd.DataFrame, str, Optional[int], Optional[str]]] = []
    # tmp: (page, bbox, df, caption, doc_number, snapshot_path)

    for p in range(len(doc)):
        page = doc[p]
        page_num = p + 1
        candidates = [c for c in extract_caption_candidates(page) if c.kind == "table"]

        tables_with_bbox: List[Tuple[pd.DataFrame, Optional[Tuple[float, float, float, float]]]] = []
        if method in ("pymupdf", "hybrid"):
            for df, bbox in _extract_tables_pymupdf(doc, page):
                tables_with_bbox.append((df, bbox))

        if (method == "pdfplumber") or (method == "hybrid" and len(tables_with_bbox) == 0):
            # pdfplumber fallback has no bbox
            for df in _extract_tables_pdfplumber(pdf_path, page_num):
                tables_with_bbox.append((df, None))

        for t_i, (df, bbox) in enumerate(tables_with_bbox):
            caption, doc_no = _assign_caption_for_bbox(bbox, candidates, preferred="above")
            snapshot_path = None
            if bbox is not None:
                try:
                    pix = page.get_pixmap(matrix=fitz.Matrix(snapshot_scale, snapshot_scale), clip=bbox)
                    snapshot_path = os.path.join(snap_dir, f"table_p{page_num}_{t_i}.png")
                    pix.save(snapshot_path)
                except Exception:
                    snapshot_path = None

            tmp.append((page_num, bbox, df, caption, doc_no, snapshot_path))

    # Sort by page then by bbox y0 (top); if no bbox, keep original order
    def sort_key(item):
        page_num, bbox, _, _, _, _ = item
        y0 = bbox[1] if bbox is not None else 1e9
        return (page_num, y0)

    tmp_sorted = sorted(tmp, key=sort_key)

    # Build assets with dedupe
    seen_fp = set()
    idx = 0
    for page_num, bbox, df, caption, doc_no, snapshot_path in tmp_sorted:
        fp = df_fingerprint(df)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        idx += 1
        label = caption.strip() if caption.strip() else f"Table {idx} (unlabeled)"
        raw_tables.append(TableAsset(
            id=f"tbl_{page_num}_{idx}",
            index=idx,
            page=page_num,
            caption=label,
            doc_number=doc_no,
            df=df,
            fingerprint=fp,
            bbox=bbox,
            snapshot_path=snapshot_path
        ))

    return raw_tables


# ----------------------------
# Image extraction
# ----------------------------

def extract_images(pdf_path: str, out_dir: str) -> List[ImageAsset]:
    """
    Extract raster images embedded in the PDF via PyMuPDF and save as PNGs.

    Returns images with deterministic 1..M indices (sorted by page and vertical position when possible).
    """
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    doc = fitz.open(pdf_path)

    tmp: List[Tuple[int, Optional[Tuple[float, float, float, float]], str, str, Optional[int]]] = []
    # tmp: (page, bbox, path, caption, doc_number)

    for p in range(len(doc)):
        page = doc[p]
        page_num = p + 1

        captions = [c for c in extract_caption_candidates(page) if c.kind == "figure"]
        images = page.get_images(full=True) or []

        # Collect image occurrences with bounding boxes if available
        occs: List[Tuple[int, Optional[Tuple[float, float, float, float]]]] = []
        for img in images:
            xref = img[0]
            try:
                rects = page.get_image_rects(xref) or []
            except Exception:
                rects = []
            if not rects:
                occs.append((xref, None))
            else:
                for r in rects:
                    occs.append((xref, tuple(r)))

        # Sort occurrences top-to-bottom for better index stability
        def occ_sort_key(o):
            _, bbox = o
            y0 = bbox[1] if bbox is not None else 1e9
            return y0

        occs = sorted(occs, key=occ_sort_key)

        for local_i, (xref, bbox) in enumerate(occs):
            # Extract pixmap from xref
            try:
                pix = fitz.Pixmap(doc, xref)
                if pix.n >= 5:  # CMYK etc -> convert to RGB
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                img_id = f"img_p{page_num}_{local_i}_{xref}"
                path = os.path.join(img_dir, f"{img_id}.png")
                pix.save(path)
            except Exception:
                continue

            # Assign caption based on bbox proximity (prefer below for figures)
            caption, doc_no = _assign_caption_for_bbox(bbox, captions, preferred="below")
            label = caption.strip() if caption.strip() else ""
            tmp.append((page_num, bbox, path, label, doc_no))

    # Sort by page then y0
    def sort_key(item):
        page_num, bbox, *_ = item
        y0 = bbox[1] if bbox is not None else 1e9
        return (page_num, y0)

    tmp_sorted = sorted(tmp, key=sort_key)

    out: List[ImageAsset] = []
    for i, (page_num, bbox, path, caption, doc_no) in enumerate(tmp_sorted, start=1):
        label = caption if caption else f"Image {i} (unlabeled)"
        out.append(ImageAsset(
            id=f"img_{page_num}_{i}",
            index=i,
            page=page_num,
            caption=label,
            doc_number=doc_no,
            path=path,
            bbox=bbox
        ))
    return out


# ----------------------------
# Paragraph helpers
# ----------------------------

def split_into_paragraphs(page_text: str) -> List[str]:
    """
    Very simple paragraph splitter.
    - First split by blank lines.
    - If that yields 1 big paragraph, split by newline runs.
    """
    txt = (page_text or "").strip()
    if not txt:
        return []
    parts = [p.strip() for p in re.split(r"\n\s*\n+", txt) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"\n+", txt) if p.strip()]
    # Final cleanup
    parts = [clean_text(p) for p in parts if clean_text(p)]
    return parts


# ----------------------------
# Orchestrator
# ----------------------------

def ingest_pdf(
    pdf_path: str,
    out_dir: str,
    chunk_size: int = 900,
    overlap: int = 150,
    table_method: str = "hybrid",
) -> PDFBundle:
    """
    Full ingestion: text chunks, page text, tables, images.
    """
    os.makedirs(out_dir, exist_ok=True)
    pdf_hash = file_sha256(pdf_path)

    page_text, text_chunks = extract_text(pdf_path, chunk_size=chunk_size, overlap=overlap)
    tables = extract_tables(pdf_path, out_dir=out_dir, method=table_method)
    images = extract_images(pdf_path, out_dir=out_dir)

    return PDFBundle(
        pdf_path=pdf_path,
        pdf_hash=pdf_hash,
        page_text=page_text,
        text_chunks=text_chunks,
        tables=tables,
        images=images
    )
