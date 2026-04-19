# Multimodal PDF RAG (Text + Tables + Images) — Streamlit

This project is a **multimodal RAG** app for PDFs:
- **Text RAG** (semantic search + page citations)
- **Table extraction + table QA** (with deterministic `show table X`)
- **Image extraction + retrieval** (with deterministic `show image X` / `show figure X`)
- **Downloads**:
  - download any shown **table as JSON**
  - download any shown **image as PNG**
- **Model switching in UI** (swap embedding models and HF LLMs to compare results)
- **Parameter tuning in UI** (chunking, top-k, LLM temperature, etc.)
- ✅ **No Ghostscript** (NO Camelot)

---

## Pre-Requisites

1. python version 3.10 +
2. Huggingface (HF) API (Optional)

---

## File structure

Only the files below are needed:

- `main.py` (Streamlit UI entry point)
- `pdf_ingest.py` (PDF extraction: text + tables + images)
- `rag_engine.py` (FAISS indexing + retrieval)
- `query_parser.py` (deterministic parsing: “show table 2”, “summarize page 3”, etc.)
- `models.py` (optional HF text LLM + optional image captioner)
- `requirements.txt`

---

## Run locally

### Streamlit: If you want to use (familiar) with streamlit
```bash
pip install -r requirements.txt
streamlit run main.py
```

### FastAPI: if you want to use (familiar) with FastAPI
```bash
pip install -r requirements.txt
uvicorn app:app  --reload
```

### if you run FastAPI
- n integer = doc_number

---

## How numbering works (important)

PDFs use different nomenclature:
- tables may be labeled **Table 2**, **Tab. 2**, **Exhibit 2**, or not labeled at all
- images may be labeled **Figure 3**, **Fig. 3**, **Image 3**, **Chart 3**, **Exhibit 3**, etc.

So the app keeps **two identifiers**:

1. **App index** (always available):
   - `Table 1..N` in the order the app extracted them
   - `Image 1..M` in the order the app extracted them

2. **Document caption number** (best-effort):
   - If the app detects captions like “Table 2: …” or “Figure 3: …”, it stores that number as `Doc #`.

**When you ask `show table 2`:**
- the app first tries to match **Doc # 2**
- if that doesn’t exist, it falls back to **Table index 2**

You can see both in:
- **Table catalog (indices & pages)**
- **Image catalog (indices & pages)**

---

## Sample prompts

### Show exact table / image (deterministic)
- `show table 2`
- `show Table 10`
- `show image 3`
- `show figure 3`
- `show all tables`
- `show all images`

### Download
- Ask `show table 2` → click **Download table as JSON**
- Ask `show image 3` → click **Download image (PNG)**

### Summaries
- `summarize table 2`
- `summaries this table 2`  *(typo-friendly)*
- `summarize image 3`
- `summarize figure 3`
- `summarize page 3`
- `summarize paragraph 2 on page 3`

Tip: after showing a table/image you can also ask:
- `summarize this table`
- `summarize this image`

### Normal RAG questions
- `what is the main conclusion?`
- `explain the methodology`
- `what does the paper say about <topic>?`

---

## Parameters you can tune (and what they do)

### Extraction
- **Table extraction method**
  - `hybrid` (default): tries **PyMuPDF table detection** first, then falls back to **pdfplumber** if needed.
  - `pymupdf`: only PyMuPDF `find_tables()` (best when tables have clear structure/lines).
  - `pdfplumber`: only pdfplumber (works for many digital PDFs; does not provide table bbox snapshots).

### Chunking (text indexing)
- **Text chunk size**
  - Larger chunks → more context per chunk, fewer total chunks.
  - Smaller chunks → more precise retrieval, but sometimes misses surrounding context.
- **Text chunk overlap**
  - Adds repeated text between consecutive chunks.
  - Helps reduce “context cut” issues when answers span chunk boundaries.

### Retrieval Top‑K
- **Top‑K text chunks**
  - How many text chunks to retrieve for a text query.
  - Higher K can improve recall but may add noise.
- **Top‑K tables**
  - For table-QA and “include tables in answers”.
- **Top‑K images**
  - For image retrieval and “include images in answers”.

### LLM generation
- **LLM OFF / ON**
  - OFF: deterministic retrieval only (fast + no model loading).
  - ON: uses a HF model to produce final answers + summaries.
- **Temperature**
  - Higher → more creative / diverse outputs.
  - Lower → more deterministic / factual style.
- **Top‑p**
  - Sampling cutoff; lower values reduce randomness.
- **Max new tokens**
  - Output length limit.

### Image captioning
- **Enable captioning**
  - Used mainly for: `summarize image X`.
  - Also optionally used when “Include images in text answers” is enabled (LLM only sees captions).

---

## Notes / limitations

- **Scanned PDFs**: if a PDF is just images (no selectable text), text extraction will be limited.
- **Vector figures**: some charts/figures are drawn as vectors and may not be extracted as raster images.
- Table extraction quality varies by PDF layout — the app provides a **cropped table snapshot** when bbox is available (PyMuPDF), which helps visually verify results.

---

## Reference

This project is based on the concepts in your provided reference script (Streamlit + PDF extraction + FAISS + embeddings) but updated to:
- remove Ghostscript/Camelot dependency,
- add deterministic `show table X` + `show image X` with downloads,
- generalize caption detection for Table/Figure/Image/Exhibit naming,
- add parameter tuning + model switching in the UI.
