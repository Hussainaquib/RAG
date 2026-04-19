
"""
rag_engine.py

Builds FAISS indexes over:
- Text chunks (SentenceTransformer)
- Tables (SentenceTransformer over caption + markdown snippet)
- Images (CLIP via SentenceTransformer)

Provides retrieval functions that always return page provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from PIL import Image

from pdf_ingest import PDFBundle, TableAsset, ImageAsset


# ----------------------------
# Utilities
# ----------------------------

def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms

def build_faiss_ip_index(vectors: np.ndarray) -> faiss.Index:
    """
    Inner-product index. Use L2-normalized vectors so IP ~= cosine similarity.
    """
    vectors = l2_normalize(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


# ----------------------------
# Bundle
# ----------------------------

@dataclass
class RAGBundle:
    pdf: PDFBundle
    text_embedder_name: str
    image_embedder_name: str

    text_index: faiss.Index
    table_index: Optional[faiss.Index]
    image_index: Optional[faiss.Index]

    # payload arrays aligned with indexes
    text_items: List[Dict[str, Any]]      # {"page": int, "content": str, "id": str}
    table_items: List[TableAsset]
    image_items: List[ImageAsset]


# ----------------------------
# Embedders (to be cached by Streamlit)
# ----------------------------

def load_embedders(text_model_name: str, image_model_name: str) -> Tuple[SentenceTransformer, SentenceTransformer]:
    """
    Returns (text_embedder, image_embedder).

    Notes:
    - text_embedder is used for text chunks + tables.
    - image_embedder is a CLIP-like model that can encode both images and text queries.
    """
    text_embedder = SentenceTransformer(text_model_name)
    image_embedder = SentenceTransformer(image_model_name)
    return text_embedder, image_embedder


# ----------------------------
# Index building
# ----------------------------

def build_rag_bundle(
    pdf_bundle: PDFBundle,
    text_embedder: SentenceTransformer,
    image_embedder: SentenceTransformer,
    text_embedder_name: str,
    image_embedder_name: str,
    table_embed_max_rows: int = 30,
) -> RAGBundle:
    """
    Build FAISS indexes for a given PDFBundle.

    table_embed_max_rows:
      Limits how many rows are included in the table embedding string to keep embeddings stable / fast.
      (This does NOT affect the actual table shown to the user.)
    """
    # Text
    text_items = [{"id": t.id, "page": t.page, "content": t.content} for t in pdf_bundle.text_chunks]
    text_corpus = [t["content"] for t in text_items]
    if len(text_corpus) == 0:
        raise ValueError("No text chunks found in the PDF.")

    text_vecs = text_embedder.encode(text_corpus, batch_size=64, show_progress_bar=False)
    text_vecs = np.array(text_vecs, dtype="float32")
    text_index = build_faiss_ip_index(text_vecs)

    # Tables
    table_items = list(pdf_bundle.tables)
    table_index = None
    if table_items:
        table_corpus: List[str] = []
        for t in table_items:
            df = t.df
            df_small = df.head(table_embed_max_rows) if len(df) > table_embed_max_rows else df
            try:
                md = df_small.to_markdown(index=False)
            except Exception:
                md = df_small.to_string(index=False)
            table_corpus.append(f"{t.caption}\nPage: {t.page}\n{md}")

        table_vecs = text_embedder.encode(table_corpus, batch_size=32, show_progress_bar=False)
        table_vecs = np.array(table_vecs, dtype="float32")
        table_index = build_faiss_ip_index(table_vecs)

    # Images (CLIP)
    image_items = list(pdf_bundle.images)
    image_index = None
    if image_items:
        pil_images = []
        for im in image_items:
            try:
                pil_images.append(Image.open(im.path).convert("RGB"))
            except Exception:
                pil_images.append(Image.new("RGB", (32, 32)))  # placeholder
        img_vecs = image_embedder.encode(pil_images, batch_size=16, show_progress_bar=False)
        img_vecs = np.array(img_vecs, dtype="float32")
        image_index = build_faiss_ip_index(img_vecs)

    return RAGBundle(
        pdf=pdf_bundle,
        text_embedder_name=text_embedder_name,
        image_embedder_name=image_embedder_name,
        text_index=text_index,
        table_index=table_index,
        image_index=image_index,
        text_items=text_items,
        table_items=table_items,
        image_items=image_items,
    )


# ----------------------------
# Retrieval
# ----------------------------

def search_text(bundle: RAGBundle, query: str, text_embedder: SentenceTransformer, k: int = 6) -> List[Dict[str, Any]]:
    qv = np.array(text_embedder.encode([query]), dtype="float32")
    qv = l2_normalize(qv)
    scores, idxs = bundle.text_index.search(qv, int(k))
    out = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0:
            continue
        it = bundle.text_items[int(idx)]
        out.append({"id": it["id"], "page": it["page"], "content": it["content"], "score": float(score)})
    return out

def search_tables(bundle: RAGBundle, query: str, text_embedder: SentenceTransformer, k: int = 3) -> List[Dict[str, Any]]:
    if bundle.table_index is None or not bundle.table_items:
        return []
    qv = np.array(text_embedder.encode([query]), dtype="float32")
    qv = l2_normalize(qv)
    scores, idxs = bundle.table_index.search(qv, int(k))
    out = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0:
            continue
        t = bundle.table_items[int(idx)]
        out.append({"table": t, "page": t.page, "caption": t.caption, "score": float(score)})
    return out

def search_images(bundle: RAGBundle, query: str, image_embedder: SentenceTransformer, k: int = 3) -> List[Dict[str, Any]]:
    if bundle.image_index is None or not bundle.image_items:
        return []
    qv = np.array(image_embedder.encode([query]), dtype="float32")
    qv = l2_normalize(qv)
    scores, idxs = bundle.image_index.search(qv, int(k))
    out = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0:
            continue
        im = bundle.image_items[int(idx)]
        out.append({"image": im, "page": im.page, "caption": im.caption, "score": float(score)})
    return out
