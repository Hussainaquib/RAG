
import os
import json
import tempfile
from typing import Optional, Dict, Any, List

import streamlit as st
import pandas as pd
from PIL import Image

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


# ----------------------------
# Streamlit config
# ----------------------------
st.set_page_config(page_title="Multimodal PDF RAG (Text + Tables + Images)", layout="wide")
st.title("📄 Multimodal PDF RAG (Text + Tables + Images)")
st.caption("Deterministic `show Table X` / `show Image X`, plus text/table/image RAG with page citations. (No Ghostscript.)")


# ----------------------------
# Caching helpers
# ----------------------------
@st.cache_resource(show_spinner=False)
def get_embedders_cached(text_model_name: str, image_model_name: str):
    return load_embedders(text_model_name, image_model_name)

@st.cache_resource(show_spinner=False)
def build_rag_cached(
    pdf_path: str,
    pdf_hash: str,
    chunk_size: int,
    overlap: int,
    table_method: str,
    text_model_name: str,
    image_model_name: str,
) -> RAGBundle:
    work_dir = os.path.join(tempfile.gettempdir(), "mmrag_streamlit")
    os.makedirs(work_dir, exist_ok=True)
    asset_dir = os.path.join(work_dir, f"assets_{pdf_hash[:12]}_{chunk_size}_{overlap}_{table_method}")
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

@st.cache_resource(show_spinner=False)
def get_llm_cached(model_name: str, hf_token: Optional[str], trust_remote_code: bool):
    return load_hf_text_llm(model_name=model_name, hf_token=hf_token, trust_remote_code=trust_remote_code)

@st.cache_resource(show_spinner=False)
def get_captioner_cached(model_name: str):
    return load_image_captioner(model_name)


# ----------------------------
# Helpers: deterministic lookup by number
# ----------------------------
def find_table_by_number(tables: List[TableAsset], number: int) -> Optional[TableAsset]:
    # 1) Try document caption number first
    by_doc = [t for t in tables if t.doc_number == number]
    if len(by_doc) == 1:
        return by_doc[0]
    if len(by_doc) > 1:
        # deterministic: earliest page
        return sorted(by_doc, key=lambda t: (t.page, t.index))[0]

    # 2) Fallback to app index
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


# ----------------------------
# Helpers: formatting + downloads
# ----------------------------
def table_to_json_bytes(t: TableAsset) -> bytes:
    payload = {
        "id": t.id,
        "index": t.index,
        "page": t.page,
        "caption": t.caption,
        "doc_number": t.doc_number,
        "columns": list(t.df.columns),
        "data": t.df.to_dict(orient="records"),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")

def basic_table_summary(df: pd.DataFrame, max_cols: int = 25) -> str:
    """
    No-LLM fallback summary.
    """
    cols = list(df.columns)
    head = df.head(5).to_dict(orient="records")
    return (
        f"- Rows: {len(df)}\n"
        f"- Columns ({min(len(cols), max_cols)} shown): {cols[:max_cols]}\n"
        f"- First 5 rows (JSON): {json.dumps(head, ensure_ascii=False)[:1200]}\n"
    )


# ----------------------------
# Sidebar: settings
# ----------------------------
with st.sidebar:
    st.header("Settings")

    st.subheader("Models")
    hf_token = st.text_input(
        "Hugging Face token (optional)",
        type="password",
        help="Only needed for gated/private Hugging Face models."
    )

    text_embedder_name = st.text_input(
        "Text/Table embedding model",
        value="sentence-transformers/all-MiniLM-L6-v2",
        help="Used for text chunks + table embeddings."
    )
    image_embedder_name = st.text_input(
        "Image embedding model (CLIP)",
        value="sentence-transformers/clip-ViT-B-32",
        help="Used for image retrieval from text queries."
    )

    st.subheader("Extraction")
    table_method = st.selectbox(
        "Table extraction method (no Ghostscript)",
        options=["hybrid", "pymupdf", "pdfplumber"],
        index=0,
        help=(
            "hybrid = try PyMuPDF (find_tables) first, then fallback to pdfplumber per page.\n"
            "pymupdf = only PyMuPDF.\n"
            "pdfplumber = only pdfplumber (no table bbox / snapshots)."
        )
    )

    st.subheader("Chunking & retrieval")
    chunk_size = st.slider("Text chunk size", min_value=200, max_value=1800, value=900, step=50)
    chunk_overlap = st.slider("Text chunk overlap", min_value=0, max_value=400, value=150, step=10)

    top_k_text = st.slider("Top-K text chunks", min_value=1, max_value=20, value=6)
    top_k_tables = st.slider("Top-K tables (for table QA)", min_value=1, max_value=10, value=3)
    top_k_images = st.slider("Top-K images (for image search)", min_value=1, max_value=10, value=3)

    include_tables_in_text_answer = st.toggle(
        "Include relevant tables in text answers",
        value=True,
        help="If enabled, top tables are shown under the answer (and optionally used in the LLM context)."
    )
    include_images_in_text_answer = st.toggle(
        "Include relevant images in text answers",
        value=False,
        help="If enabled, top images are shown under the answer (LLM still sees only captions)."
    )

    st.subheader("LLM")
    llm_mode = st.selectbox(
        "Answer generation",
        options=["LLM OFF (retrieval only)", "LLM ON (HF Transformers)"],
        index=0
    )

    default_llm = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    llm_model_name = st.text_input(
        "HF LLM model name",
        value=default_llm,
        help="Use smaller models for CPU. You can paste any HF model id."
    )
    trust_remote_code = st.toggle(
        "trust_remote_code",
        value=False,
        help="Enable only if you trust the model repo."
    )

    temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.2, step=0.05)
    top_p = st.slider("Top-p", min_value=0.1, max_value=1.0, value=0.95, step=0.05)
    max_new_tokens = st.slider("Max new tokens", min_value=32, max_value=1024, value=256, step=32)

    st.subheader("Image captioning (for image summaries)")
    captioning_enabled = st.toggle("Enable captioning", value=True)
    captioner_model = st.text_input(
        "Captioning model",
        value="Salesforce/blip-image-captioning-base",
        help="Used when you ask: 'summarize image 3'."
    )
    caption_max_new_tokens = st.slider("Caption max new tokens", min_value=10, max_value=200, value=50, step=5)


# ----------------------------
# Upload + build indexes
# ----------------------------
uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

if "rag" not in st.session_state:
    st.session_state.rag = None
if "chat" not in st.session_state:
    st.session_state.chat = []
if "last_table_index" not in st.session_state:
    st.session_state.last_table_index = None
if "last_image_index" not in st.session_state:
    st.session_state.last_image_index = None

if uploaded is None:
    st.info("Upload a PDF to start. Then try: `show table 1`, `show image 1`, or ask a question.")
    st.stop()

work_dir = os.path.join(tempfile.gettempdir(), "mmrag_streamlit")
os.makedirs(work_dir, exist_ok=True)
pdf_path = os.path.join(work_dir, uploaded.name)

with open(pdf_path, "wb") as f:
    f.write(uploaded.read())

# pdf_hash
import hashlib
h = hashlib.sha256()
with open(pdf_path, "rb") as f:
    h.update(f.read())
pdf_hash = h.hexdigest()

with st.spinner("Building / loading indexes..."):
    rag: RAGBundle = build_rag_cached(
        pdf_path=pdf_path,
        pdf_hash=pdf_hash,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
        table_method=table_method,
        text_model_name=text_embedder_name,
        image_model_name=image_embedder_name,
    )
st.session_state.rag = rag

# Load embedders (cached)
text_embedder, image_embedder = get_embedders_cached(text_embedder_name, image_embedder_name)

# Optional models
llm: Optional[HFTextLLM] = None
if llm_mode.startswith("LLM ON"):
    with st.spinner("Loading LLM..."):
        try:
            llm = get_llm_cached(llm_model_name, hf_token or None, trust_remote_code)
            st.sidebar.success("LLM loaded.")
        except Exception as e:
            st.sidebar.error(f"Failed to load LLM: {e}")
            llm = None

captioner: Optional[ImageCaptioner] = None
if captioning_enabled:
    with st.spinner("Loading captioner..."):
        try:
            captioner = get_captioner_cached(captioner_model)
            st.sidebar.success("Captioner loaded.")
        except Exception as e:
            st.sidebar.error(f"Failed to load captioner: {e}")
            captioner = None


# ----------------------------
# Quick catalog (helps user know numbers)
# ----------------------------
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Text chunks", len(rag.text_items))
with col2:
    st.metric("Tables", len(rag.table_items))
with col3:
    st.metric("Images", len(rag.image_items))

with st.expander("📚 Table catalog (indices & pages)", expanded=False):
    if not rag.table_items:
        st.info("No tables extracted.")
    else:
        for t in rag.table_items:
            docno = f"(Doc # {t.doc_number})" if t.doc_number is not None else ""
            st.write(f"**Table {t.index}** {docno} — Page {t.page} — {t.caption}")

with st.expander("🖼️ Image catalog (indices & pages)", expanded=False):
    if not rag.image_items:
        st.info("No images extracted.")
    else:
        for im in rag.image_items:
            docno = f"(Doc # {im.doc_number})" if im.doc_number is not None else ""
            st.write(f"**Image {im.index}** {docno} — Page {im.page} — {im.caption}")


# ----------------------------
# Chat rendering helpers
# ----------------------------
def render_table(t: TableAsset, show_snapshot: bool = True):
    st.markdown(f"### Table {t.index} — Page {t.page}")
    st.caption(t.caption)

    if show_snapshot and t.snapshot_path and os.path.exists(t.snapshot_path):
        with st.expander("Table snapshot (cropped from PDF)"):
            st.image(t.snapshot_path, use_container_width=True)

    st.dataframe(t.df, use_container_width=True)

    st.download_button(
        label="⬇️ Download table as JSON",
        data=table_to_json_bytes(t),
        file_name=f"table_{t.index}_page_{t.page}.json",
        mime="application/json",
        key=f"dl_tbl_{t.id}",
    )

def render_image(im: ImageAsset):
    st.markdown(f"### Image {im.index} — Page {im.page}")
    st.caption(im.caption)

    st.image(im.path, use_container_width=True)

    with open(im.path, "rb") as f:
        st.download_button(
            label="⬇️ Download image (PNG)",
            data=f.read(),
            file_name=f"image_{im.index}_page_{im.page}.png",
            mime="image/png",
            key=f"dl_img_{im.id}",
        )


def llm_answer_from_context(question: str, context_blocks: List[str], pages: List[int]) -> str:
    """
    Ask LLM to answer using only context.
    """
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
    return llm.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)  # type: ignore[union-attr]


# ----------------------------
# Handle user query
# ----------------------------
def handle_user_query(q: str) -> Dict[str, Any]:
    parsed = parse_query(q)

    # "summarize this table" without number => use last table if available
    if parsed.intent == INTENT_QA and parsed.wants_summary and parsed.table_number is None and st.session_state.last_table_index:
        parsed.intent = INTENT_SUMMARY_TABLE
        parsed.table_number = int(st.session_state.last_table_index)

    if parsed.intent == INTENT_QA and parsed.wants_summary and parsed.image_number is None and st.session_state.last_image_index:
        parsed.intent = INTENT_SUMMARY_IMAGE
        parsed.image_number = int(st.session_state.last_image_index)

    if parsed.intent == INTENT_SHOW_ALL_TABLES:
        return {"type": "tables_all"}

    if parsed.intent == INTENT_SHOW_ALL_IMAGES:
        return {"type": "images_all"}

    if parsed.intent in (INTENT_SHOW_TABLE, INTENT_SUMMARY_TABLE):
        n = parsed.table_number
        if n is None:
            return {"type": "error", "message": "Please specify a table number (e.g., 'show table 2')."}
        t = find_table_by_number(rag.table_items, int(n))
        if t is None:
            return {"type": "error", "message": f"Table {n} not found. Check the Table catalog."}
        st.session_state.last_table_index = t.index

        if parsed.intent == INTENT_SHOW_TABLE:
            return {"type": "table_show", "table": t}

        # summary
        if llm is None:
            summary = basic_table_summary(t.df)
            return {"type": "table_summary", "table": t, "summary": summary, "sources": [t.page]}

        # LLM table summary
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
        out = llm.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        return {"type": "table_summary", "table": t, "summary": out, "sources": [t.page]}

    if parsed.intent in (INTENT_SHOW_IMAGE, INTENT_SUMMARY_IMAGE):
        n = parsed.image_number
        if n is None:
            return {"type": "error", "message": "Please specify an image number (e.g., 'show image 3' or 'show figure 3')."}
        im = find_image_by_number(rag.image_items, int(n))
        if im is None:
            return {"type": "error", "message": f"Image {n} not found. Check the Image catalog."}
        st.session_state.last_image_index = im.index

        if parsed.intent == INTENT_SHOW_IMAGE:
            return {"type": "image_show", "image": im}

        # summary
        caption_text = ""
        if captioner is not None:
            try:
                pil = Image.open(im.path).convert("RGB")
                caption_text = captioner.caption(pil, max_new_tokens=caption_max_new_tokens)
            except Exception as e:
                caption_text = f"(captioning failed: {e})"

        if llm is None:
            # No LLM: return caption only
            summary = f"- Caption (model): {caption_text}\n- PDF caption (if detected): {im.caption}\n"
            return {"type": "image_summary", "image": im, "summary": summary, "sources": [im.page]}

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
        out = llm.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        return {"type": "image_summary", "image": im, "summary": out, "sources": [im.page], "caption": caption_text}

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
                return {"type": "error", "message": "Please specify a paragraph number (e.g., 'summarize paragraph 2 on page 3')."}
            if para_no < 1 or para_no > len(paragraphs):
                return {
                    "type": "error",
                    "message": f"Paragraph {para_no} not found on page {page}. Page {page} has {len(paragraphs)} paragraphs."
                }
            target = paragraphs[para_no - 1]
            if llm is None:
                summary = target[:1500] + ("..." if len(target) > 1500 else "")
                return {
                    "type": "paragraph_summary",
                    "page": int(page),
                    "paragraph": int(para_no),
                    "summary": summary,
                    "sources": [int(page)],
                    "paragraphs": paragraphs
                }
            prompt = f"""Summarize the following paragraph from a PDF.

Page: {page}
Paragraph: {para_no}

Paragraph text:
{target}

End with: Sources: Page {page}
"""
            out = llm.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
            return {
                "type": "paragraph_summary",
                "page": int(page),
                "paragraph": int(para_no),
                "summary": out,
                "sources": [int(page)],
                "paragraphs": paragraphs
            }

        # Summary page
        if llm is None:
            summary = clean_text(text)[:2000] + ("..." if len(text) > 2000 else "")
            return {"type": "page_summary", "page": int(page), "summary": summary, "sources": [int(page)], "paragraphs": paragraphs}

        prompt = f"""Summarize the following PDF page.

Page: {page}

Page text:
{text}

Guidelines:
- Provide a concise summary.
- If the page is mostly headers/footers, say so.
End with: Sources: Page {page}
"""
        out = llm.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        return {"type": "page_summary", "page": int(page), "summary": out, "sources": [int(page)], "paragraphs": paragraphs}

    # Default: QA / RAG
    hits_text = search_text(rag, q, text_embedder=text_embedder, k=top_k_text)
    pages = sorted(set([h["page"] for h in hits_text]))
    ctx_blocks = [f"[Page {h['page']}] {h['content']}" for h in hits_text]

    result: Dict[str, Any] = {
        "type": "qa",
        "question": q,
        "hits_text": hits_text,
        "sources": pages,
    }

    # Optional: attach tables + images
    if include_tables_in_text_answer:
        hits_tbl = search_tables(rag, q, text_embedder=text_embedder, k=top_k_tables)
        result["hits_tables"] = hits_tbl
    if include_images_in_text_answer:
        hits_img = search_images(rag, q, image_embedder=image_embedder, k=top_k_images)
        result["hits_images"] = hits_img

    if llm is None:
        result["answer"] = "LLM is OFF. Showing the most relevant PDF passages (with page numbers)."
        return result

    # Add table markdown to LLM context (optional)
    if include_tables_in_text_answer and result.get("hits_tables"):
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
    if include_images_in_text_answer and result.get("hits_images"):
        for it in result["hits_images"]:
            im: ImageAsset = it["image"]
            cap_text = im.caption
            if captioner is not None:
                try:
                    pil = Image.open(im.path).convert("RGB")
                    cap_model = captioner.caption(pil, max_new_tokens=caption_max_new_tokens)
                    cap_text = f"{im.caption}\nCaption(model): {cap_model}"
                except Exception:
                    pass
            ctx_blocks.append(f"[Page {im.page}] IMAGE: {cap_text}")
            pages.append(im.page)

    result["answer"] = llm_answer_from_context(q, ctx_blocks, pages)
    result["sources"] = sorted(set(pages))
    return result


# ----------------------------
# Chat history UI
# ----------------------------
st.subheader("Chat")

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        payload = m["content"]
        if m["role"] == "user":
            st.write(payload)
            continue

        # assistant payload is a dict
        if not isinstance(payload, dict):
            st.write(payload)
            continue

        ptype = payload.get("type")

        if ptype == "error":
            st.error(payload.get("message", "Error"))
        elif ptype == "tables_all":
            st.markdown("## All extracted tables")
            if not rag.table_items:
                st.info("No tables extracted.")
            for t in rag.table_items:
                render_table(t)
        elif ptype == "images_all":
            st.markdown("## All extracted images")
            if not rag.image_items:
                st.info("No images extracted.")
            for im in rag.image_items:
                render_image(im)
        elif ptype == "table_show":
            render_table(payload["table"])
        elif ptype == "table_summary":
            render_table(payload["table"])
            st.markdown("#### Summary")
            st.markdown(payload.get("summary", ""))
            if payload.get("sources"):
                st.caption("Sources: " + ", ".join([f"Page {p}" for p in payload["sources"]]))
        elif ptype == "image_show":
            render_image(payload["image"])
        elif ptype == "image_summary":
            render_image(payload["image"])
            st.markdown("#### Summary")
            st.markdown(payload.get("summary", ""))
            if payload.get("sources"):
                st.caption("Sources: " + ", ".join([f"Page {p}" for p in payload["sources"]]))
        elif ptype == "page_summary":
            st.markdown(f"### Page {payload['page']} summary")
            st.markdown(payload.get("summary", ""))
            if payload.get("sources"):
                st.caption("Sources: " + ", ".join([f"Page {p}" for p in payload["sources"]]))
            with st.expander("Extracted paragraphs"):
                for i, para in enumerate(payload.get("paragraphs", []), start=1):
                    st.write(f"**Paragraph {i}**: {para}")
        elif ptype == "paragraph_summary":
            st.markdown(f"### Page {payload['page']} — Paragraph {payload['paragraph']} summary")
            st.markdown(payload.get("summary", ""))
            if payload.get("sources"):
                st.caption("Sources: " + ", ".join([f"Page {p}" for p in payload["sources"]]))
            with st.expander("All paragraphs on this page"):
                for i, para in enumerate(payload.get("paragraphs", []), start=1):
                    st.write(f"**Paragraph {i}**: {para}")
        elif ptype == "qa":
            st.markdown(payload.get("answer", ""))
            if payload.get("sources"):
                st.caption("Sources: " + ", ".join([f"Page {p}" for p in payload["sources"]]))

            with st.expander("Retrieved text chunks"):
                for h in payload.get("hits_text", []):
                    st.write(f"**Page {h['page']}** (score={h['score']:.3f})")
                    st.write(h["content"])

            if payload.get("hits_tables"):
                with st.expander("Retrieved tables"):
                    for t in payload["hits_tables"]:
                        tab: TableAsset = t["table"]
                        st.write(f"**Table {tab.index} — Page {tab.page}** (score={t['score']:.3f})")
                        st.caption(tab.caption)
                        st.dataframe(tab.df, use_container_width=True)

            if payload.get("hits_images"):
                with st.expander("Retrieved images"):
                    for it in payload["hits_images"]:
                        im: ImageAsset = it["image"]
                        st.write(f"**Image {im.index} — Page {im.page}** (score={it['score']:.3f})")
                        st.caption(im.caption)
                        st.image(im.path, use_container_width=True)
        else:
            st.write(payload)


q = st.chat_input("Ask a question… (e.g., 'show table 2', 'show image 3', 'summarize page 3', 'what is the conclusion?')")

if q:
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)

    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            payload = handle_user_query(q)
        st.session_state.chat.append({"role": "assistant", "content": payload})
        st.rerun()
