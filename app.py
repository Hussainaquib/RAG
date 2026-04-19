import os
import io
import json
import hashlib
import tempfile
from functools import lru_cache
from typing import Optional, Dict, Any, List, Tuple

import pandas as pd
from PIL import Image

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse
from pydantic import BaseModel
from fastapi.encoders import jsonable_encoder
from pdf_ingest import ingest_pdf, split_into_paragraphs, PDFBundle, TableAsset, ImageAsset, clean_text
from rag_engine import load_embedders, build_rag_bundle, search_text, search_tables, search_images, RAGBundle
from query_parser import (
    parse_query,
    INTENT_QA,
    INTENT_SHOW_ALL_TABLES,
    INTENT_SHOW_ALL_IMAGES,
    INTENT_SHOW_TABLE,
    INTENT_SHOW_IMAGE,
    INTENT_SUMMARY_TABLE,
    INTENT_SUMMARY_IMAGE,
    INTENT_SUMMARY_PAGE,
    INTENT_SUMMARY_PARAGRAPH,
)
from models import load_hf_text_llm, load_image_captioner, HFTextLLM, ImageCaptioner

app = FastAPI(title="Multimodal PDF RAG API (Text + Tables + Images)")

# --------------------------------------------------------------------------------------
# In-memory store: pdf_id -> (rag_bundle, settings)
# --------------------------------------------------------------------------------------
PDF_STORE: Dict[str, Dict[str, Any]] = {}

WORK_DIR = os.path.join(tempfile.gettempdir(), "mmrag_api")
os.makedirs(WORK_DIR, exist_ok=True)


# --------------------------------------------------------------------------------------
# Caching helpers (replacement for st.cache_resource)
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def get_embedders_cached(text_model_name: str, image_model_name: str):
    return load_embedders(text_model_name, image_model_name)

@lru_cache(maxsize=8)
def get_llm_cached(model_name: str, hf_token: Optional[str], trust_remote_code: bool):
    return load_hf_text_llm(model_name=model_name, hf_token=hf_token, trust_remote_code=trust_remote_code)

@lru_cache(maxsize=8)
def get_captioner_cached(model_name: str):
    return load_image_captioner(model_name)


def build_rag(
    pdf_path: str,
    pdf_hash: str,
    chunk_size: int,
    overlap: int,
    table_method: str,
    text_model_name: str,
    image_model_name: str,
) -> RAGBundle:
    asset_dir = os.path.join(WORK_DIR, f"assets_{pdf_hash[:12]}_{chunk_size}_{overlap}_{table_method}")
    os.makedirs(asset_dir, exist_ok=True)

    pdf_bundle: PDFBundle = ingest_pdf(
        pdf_path=pdf_path,
        out_dir=asset_dir,
        chunk_size=int(chunk_size),
        overlap=int(overlap),
        table_method=table_method,
    )

    text_embedder, image_embedder = get_embedders_cached(text_model_name, image_model_name)

    rag = build_rag_bundle(
        pdf_bundle=pdf_bundle,
        text_embedder=text_embedder,
        image_embedder=image_embedder,
        text_embedder_name=text_model_name,
        image_embedder_name=image_model_name,
    )
    return rag


# --------------------------------------------------------------------------------------
# Deterministic lookup helpers
# --------------------------------------------------------------------------------------
def find_table_by_number(tables: List[TableAsset], number: int) -> Optional[TableAsset]:
    by_doc = [t for t in tables if t.doc_number == number]
    if len(by_doc) == 1:
        return by_doc[0]
    if len(by_doc) > 1:
        return sorted(by_doc, key=lambda t: (t.page, t.index))[0]
    for t in tables:
        if t.index == number:
            return t
    return None

def find_image_by_number(images: List[ImageAsset], number: int) -> Optional[ImageAsset]:
    by_doc = [im for im in images if im.doc_number == number]
    if len(by_doc) == 1:
        return by_doc[0]
    if len(by_doc) > 1:
        return sorted(by_doc, key=lambda im: (im.page, im.index))[0]
    for im in images:
        if im.index == number:
            return im
    return None


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------
def table_to_json_payload(t: TableAsset) -> Dict[str, Any]:
    return {
        "id": t.id,
        "index": t.index,
        "page": t.page,
        "caption": t.caption,
        "doc_number": t.doc_number,
        "columns": list(t.df.columns),
        "data": t.df.to_dict(orient="records"),
    }

def basic_table_summary(df: pd.DataFrame, max_cols: int = 25) -> str:
    cols = list(df.columns)
    head = df.head(5).to_dict(orient="records")
    return (
        f"- Rows: {len(df)}\n"
        f"- Columns ({min(len(cols), max_cols)} shown): {cols[:max_cols]}\n"
        f"- First 5 rows (JSON): {json.dumps(head, ensure_ascii=False)[:1200]}\n"
    )


def llm_answer_from_context(
    llm: HFTextLLM,
    question: str,
    context_blocks: List[str],
    pages: List[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    ctx = "\n\n".join(context_blocks)
    page_str = ", ".join([f"Page {p}" for p in sorted(set(pages))])

    prompt = f"""You are answering questions about a PDF.
Answer ONLY using the provided context from the PDF.
If the answer is not present, say you cannot find it in the PDF.

Question:
{question}

Context:
{ctx}

Instructions:
- Give a clear answer.
- If you quote numbers or specific facts, mention the page.
- End with: Sources: {page_str}
"""
    return llm.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)


# --------------------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------------------
class QueryRequest(BaseModel):
    q: str

    # retrieval
    top_k_text: int = 6
    top_k_tables: int = 3
    top_k_images: int = 3
    include_tables_in_text_answer: bool = True
    include_images_in_text_answer: bool = False

    # LLM
    llm_on: bool = False
    hf_token: Optional[str] = None
    llm_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    trust_remote_code: bool = False
    temperature: float = 0.2
    top_p: float = 0.95
    max_new_tokens: int = 256

    # Captioning
    captioning_enabled: bool = True
    captioner_model: str = "Salesforce/blip-image-captioning-base"
    caption_max_new_tokens: int = 50


# --------------------------------------------------------------------------------------
# Core handler (ported from handle_user_query, with store instead of st.session_state)
# --------------------------------------------------------------------------------------
def handle_user_query(rag: RAGBundle, settings: Dict[str, Any], req: QueryRequest) -> Dict[str, Any]:
    q = req.q
    parsed = parse_query(q)

    # last selection support
    last_table_index = settings.get("last_table_index")
    last_image_index = settings.get("last_image_index")

    if parsed.intent == INTENT_QA and parsed.wants_summary and parsed.table_number is None and last_table_index:
        parsed.intent = INTENT_SUMMARY_TABLE
        parsed.table_number = int(last_table_index)

    if parsed.intent == INTENT_QA and parsed.wants_summary and parsed.image_number is None and last_image_index:
        parsed.intent = INTENT_SUMMARY_IMAGE
        parsed.image_number = int(last_image_index)

    # optional models
    llm: Optional[HFTextLLM] = None
    if req.llm_on:
        try:
            llm = get_llm_cached(req.llm_model_name, req.hf_token, req.trust_remote_code)
        except Exception as e:
            llm = None
            settings["llm_error"] = str(e)

    captioner: Optional[ImageCaptioner] = None
    if req.captioning_enabled:
        try:
            captioner = get_captioner_cached(req.captioner_model)
        except Exception:
            captioner = None

    # embedders
    text_embedder, image_embedder = get_embedders_cached(
        settings["text_embedder_name"],
        settings["image_embedder_name"],
    )

    if parsed.intent == INTENT_SHOW_ALL_TABLES:
        return {
            "type": "tables_all",
            "tables": [
                {"index": t.index, "page": t.page, "caption": t.caption, "doc_number": t.doc_number}
                for t in rag.table_items
            ],
        }

    if parsed.intent == INTENT_SHOW_ALL_IMAGES:
        return {
            "type": "images_all",
            "images": [
                {"index": im.index, "page": im.page, "caption": im.caption, "doc_number": im.doc_number}
                for im in rag.image_items
            ],
        }

    if parsed.intent in (INTENT_SHOW_TABLE, INTENT_SUMMARY_TABLE):
        n = parsed.table_number
        if n is None:
            return {"type": "error", "message": "Please specify a table number (e.g., 'show table 2')."}
        t = find_table_by_number(rag.table_items, int(n))
        if t is None:
            return {"type": "error", "message": f"Table {n} not found."}

        settings["last_table_index"] = t.index

        if parsed.intent == INTENT_SHOW_TABLE:
            return {"type": "table_show", "table": table_to_json_payload(t), "sources": [t.page]}

        # summary table
        if llm is None:
            return {
                "type": "table_summary",
                "table": table_to_json_payload(t),
                "summary": basic_table_summary(t.df),
                "sources": [t.page],
            }

        df = t.df
        df_small = df.head(30) if len(df) > 30 else df
        try:
            md = df_small.to_markdown(index=False)
        except Exception:
            md = df_small.to_string(index=False)

        prompt = f"""Summarize the following table from a PDF in a helpful way.
- Mention what the table is about (use the caption if helpful).
- Highlight key columns and notable values / patterns.
- If totals / trends are visible, mention them.
- Keep it concise and structured (bullets are ok).

Caption: {t.caption}
Page: {t.page}

Table:
{md}

End with: Sources: Page {t.page}
"""
        out = llm.generate(prompt, max_new_tokens=req.max_new_tokens, temperature=req.temperature, top_p=req.top_p)
        return {"type": "table_summary", "table": table_to_json_payload(t), "summary": out, "sources": [t.page]}

    if parsed.intent in (INTENT_SHOW_IMAGE, INTENT_SUMMARY_IMAGE):
        n = parsed.image_number
        if n is None:
            return {"type": "error", "message": "Please specify an image number (e.g., 'show image 3')."}
        im = find_image_by_number(rag.image_items, int(n))
        if im is None:
            return {"type": "error", "message": f"Image {n} not found."}

        settings["last_image_index"] = im.index

        if parsed.intent == INTENT_SHOW_IMAGE:
            # return metadata + a URL to fetch binary
            return {
                "type": "image_show",
                "image": {"index": im.index, "page": im.page, "caption": im.caption, "doc_number": im.doc_number},
                "image_url": f"/pdfs/{settings['pdf_id']}/images/{im.index}/file",
                "sources": [im.page],
            }

        # summary image
        caption_text = ""
        if captioner is not None:
            try:
                pil = Image.open(im.path).convert("RGB")
                caption_text = captioner.caption(pil, max_new_tokens=req.caption_max_new_tokens)
            except Exception as e:
                caption_text = f"(captioning failed: {e})"

        if llm is None:
            summary = f"- Caption (model): {caption_text}\n- PDF caption (if detected): {im.caption}\n"
            return {"type": "image_summary", "summary": summary, "sources": [im.page], "caption": caption_text}

        prompt = f"""You are given an image from a PDF (as text captions).
Write a short, helpful summary of what the image likely shows.

PDF page: {im.page}
PDF caption (detected): {im.caption}
Captioning model output: {caption_text}

Guidelines:
- If it's a chart/diagram, describe the main message at a high level.
- If information is insufficient, say what you can infer and what you cannot.
End with: Sources: Page {im.page}
"""
        out = llm.generate(prompt, max_new_tokens=req.max_new_tokens, temperature=req.temperature, top_p=req.top_p)
        return {"type": "image_summary", "summary": out, "sources": [im.page], "caption": caption_text}

    if parsed.intent in (INTENT_SUMMARY_PAGE, INTENT_SUMMARY_PARAGRAPH):
        page = parsed.page_number
        if page is None:
            return {"type": "error", "message": "Please specify a page number (e.g., 'summarize page 3')."}
        text = rag.pdf.page_text.get(int(page), "")
        if not text.strip():
            return {"type": "error", "message": f"No text extracted for page {page}."}

        paragraphs = split_into_paragraphs(text)

        if parsed.intent == INTENT_SUMMARY_PARAGRAPH:
            para_no = parsed.paragraph_number
            if para_no is None:
                return {"type": "error", "message": "Please specify paragraph number (e.g., 'summarize paragraph 2 on page 3')."}
            if para_no < 1 or para_no > len(paragraphs):
                return {"type": "error", "message": f"Paragraph {para_no} not found on page {page}."}

            target = paragraphs[para_no - 1]
            if llm is None:
                summary = target[:1500] + ("..." if len(target) > 1500 else "")
                return {"type": "paragraph_summary", "page": int(page), "paragraph": int(para_no), "summary": summary, "sources": [int(page)]}

            prompt = f"""Summarize the following paragraph from a PDF.

Page: {page}
Paragraph: {para_no}

Paragraph text:
{target}

End with: Sources: Page {page}
"""
            out = llm.generate(prompt, max_new_tokens=req.max_new_tokens, temperature=req.temperature, top_p=req.top_p)
            return {"type": "paragraph_summary", "page": int(page), "paragraph": int(para_no), "summary": out, "sources": [int(page)]}

        # summary page
        if llm is None:
            summary = clean_text(text)[:2000] + ("..." if len(text) > 2000 else "")
            return {"type": "page_summary", "page": int(page), "summary": summary, "sources": [int(page)]}

        prompt = f"""Summarize the following PDF page.

Page: {page}

Page text:
{text}

Guidelines:
- Provide a concise summary.
- If the page is mostly headers/footers, say so.
End with: Sources: Page {page}
"""
        out = llm.generate(prompt, max_new_tokens=req.max_new_tokens, temperature=req.temperature, top_p=req.top_p)
        return {"type": "page_summary", "page": int(page), "summary": out, "sources": [int(page)]}

    # Default: QA / RAG
    hits_text = search_text(rag, q, text_embedder=text_embedder, k=req.top_k_text)
    pages = sorted(set([h["page"] for h in hits_text]))
    ctx_blocks = [f"[Page {h['page']}] {h['content']}" for h in hits_text]

    result: Dict[str, Any] = {
        "type": "qa",
        "question": q,
        "hits_text": hits_text,
        "sources": pages,
    }

    if req.include_tables_in_text_answer:
        result["hits_tables"] = search_tables(rag, q, text_embedder=text_embedder, k=req.top_k_tables)
    if req.include_images_in_text_answer:
        result["hits_images"] = search_images(rag, q, image_embedder=image_embedder, k=req.top_k_images)

    if llm is None:
        result["answer"] = "LLM is OFF. Showing the most relevant PDF passages (with page numbers)."
        return result

    # Add table markdown to LLM context (optional)
    if req.include_tables_in_text_answer and result.get("hits_tables"):
        for t in result["hits_tables"]:
            tab: TableAsset = t["table"]
            df_small = tab.df.head(15) if len(tab.df) > 15 else tab.df
            try:
                md = df_small.to_markdown(index=False)
            except Exception:
                md = df_small.to_string(index=False)
            ctx_blocks.append(f"[Page {tab.page}] TABLE: {tab.caption}\n{md}")
            pages.append(tab.page)

    # Add image captions to LLM context (optional)
    if req.include_images_in_text_answer and result.get("hits_images"):
        for it in result["hits_images"]:
            im: ImageAsset = it["image"]
            cap_text = im.caption
            if captioner is not None:
                try:
                    pil = Image.open(im.path).convert("RGB")
                    cap_model = captioner.caption(pil, max_new_tokens=req.caption_max_new_tokens)
                    cap_text = f"{im.caption}\nCaption(model): {cap_model}"
                except Exception:
                    pass
            ctx_blocks.append(f"[Page {im.page}] IMAGE: {cap_text}")
            pages.append(im.page)

    result["answer"] = llm_answer_from_context(
        llm=llm,
        question=q,
        context_blocks=ctx_blocks,
        pages=pages,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
    )
    result["sources"] = sorted(set(pages))
    return result


# --------------------------------------------------------------------------------------
# API endpoints
# --------------------------------------------------------------------------------------
@app.post("/pdfs")
async def upload_pdf(
    file: UploadFile = File(...),

    # extraction/index settings (match your Streamlit defaults)
    table_method: str = Form("hybrid"),
    chunk_size: int = Form(900),
    overlap: int = Form(150),

    # embedder model names
    text_embedder_name: str = Form("sentence-transformers/all-MiniLM-L6-v2"),
    image_embedder_name: str = Form("sentence-transformers/clip-ViT-B-32"),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Upload a PDF file.")

    pdf_bytes = await file.read()
    h = hashlib.sha256()
    h.update(pdf_bytes)
    pdf_id = h.hexdigest()

    pdf_path = os.path.join(WORK_DIR, f"{pdf_id}.pdf")
    with open(pdf_path, "wb") as f:
        f.write(pdf_bytes)

    rag = build_rag(
        pdf_path=pdf_path,
        pdf_hash=pdf_id,
        chunk_size=int(chunk_size),
        overlap=int(overlap),
        table_method=table_method,
        text_model_name=text_embedder_name,
        image_model_name=image_embedder_name,
    )

    PDF_STORE[pdf_id] = {
        "pdf_id": pdf_id,
        "pdf_path": pdf_path,
        "rag": rag,
        "text_embedder_name": text_embedder_name,
        "image_embedder_name": image_embedder_name,
        "table_method": table_method,
        "chunk_size": int(chunk_size),
        "overlap": int(overlap),
        "last_table_index": None,
        "last_image_index": None,
    }

    return {
        "pdf_id": pdf_id,
        "stats": {"text_chunks": len(rag.text_items), "tables": len(rag.table_items), "images": len(rag.image_items)},
    }


@app.get("/pdfs/{pdf_id}/catalog")
def get_catalog(pdf_id: str):
    item = PDF_STORE.get(pdf_id)
    if not item:
        raise HTTPException(status_code=404, detail="Unknown pdf_id. Upload first.")

    rag: RAGBundle = item["rag"]
    return {
        "pdf_id": pdf_id,
        "tables": [
            {"index": t.index, "page": t.page, "caption": t.caption, "doc_number": t.doc_number}
            for t in rag.table_items
        ],
        "images": [
            {"index": im.index, "page": im.page, "caption": im.caption, "doc_number": im.doc_number}
            for im in rag.image_items
        ],
    }


@app.post("/pdfs/{pdf_id}/query")
def query_pdf(pdf_id: str, req: QueryRequest):
    item = PDF_STORE.get(pdf_id)
    if not item:
        raise HTTPException(status_code=404, detail="Unknown pdf_id. Upload first.")

    rag: RAGBundle = item["rag"]
    # store pdf_id into settings so URLs can be built in handler
    item["pdf_id"] = pdf_id
    out = handle_user_query(rag=rag, settings=item, req=req)
    return JSONResponse(content=jsonable_encoder(out))


@app.get("/pdfs/{pdf_id}/tables/{n}")
def get_table_json(pdf_id: str, n: int):
    item = PDF_STORE.get(pdf_id)
    if not item:
        raise HTTPException(status_code=404, detail="Unknown pdf_id.")
    rag: RAGBundle = item["rag"]

    t = find_table_by_number(rag.table_items, int(n))
    if t is None:
        raise HTTPException(status_code=404, detail=f"Table {n} not found.")
    return table_to_json_payload(t)


@app.get("/pdfs/{pdf_id}/tables/{n}/snapshot")
def get_table_snapshot(pdf_id: str, n: int):
    item = PDF_STORE.get(pdf_id)
    if not item:
        raise HTTPException(status_code=404, detail="Unknown pdf_id.")
    rag: RAGBundle = item["rag"]

    t = find_table_by_number(rag.table_items, int(n))
    if t is None or not t.snapshot_path or not os.path.exists(t.snapshot_path):
        raise HTTPException(status_code=404, detail="Snapshot not available.")
    return FileResponse(t.snapshot_path, media_type="image/png")


@app.get("/pdfs/{pdf_id}/images/{n}/file")
def get_image_file(pdf_id: str, n: int):
    item = PDF_STORE.get(pdf_id)
    if not item:
        raise HTTPException(status_code=404, detail="Unknown pdf_id.")
    rag: RAGBundle = item["rag"]

    im = find_image_by_number(rag.image_items, int(n))
    if im is None or not os.path.exists(im.path):
        raise HTTPException(status_code=404, detail=f"Image {n} not found.")
    return FileResponse(im.path, media_type="image/png")