from __future__ import annotations

import math
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import pytesseract
from docx import Document
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pdf2image import convert_from_bytes

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
WORKSPACE_DIR = BASE_DIR / "workspace"
UPLOAD_DIR.mkdir(exist_ok=True)
WORKSPACE_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Chunk Tuning Lab")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@dataclass
class SourceBlock:
    file_name: str
    file_path: str
    page: int | None
    block_type: str
    heading: str | None
    text: str
    used_ocr: bool = False


@dataclass
class Chunk:
    chunk_id: int
    strategy: str
    file_name: str
    heading: str | None
    pages: list[int]
    start_block: int
    end_block: int
    text: str
    token_count: int
    quality_notes: list[str]


# -------------------------
# Utilities
# -------------------------

def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9%#@:/._-]+", (text or "").lower())


def sentence_split(text: str) -> list[str]:
    text = text.replace("\r", "\n")
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [normalize_whitespace(p) for p in parts if normalize_whitespace(p)]


def paragraph_split(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [normalize_whitespace(p) for p in parts if normalize_whitespace(p)]


def detect_heading(line: str) -> bool:
    line = line.strip()
    if not line:
        return False
    if re.match(r"^(section|clause|appendix|schedule)\b", line, re.I):
        return True
    if re.match(r"^[A-Z][A-Za-z0-9\s\-]{0,80}$", line) and len(line.split()) <= 10:
        return True
    return False


def infer_quality_notes(text: str, token_count: int) -> list[str]:
    notes: list[str] = []
    if token_count < 25:
        notes.append("Very small chunk: sharp but may lose context.")
    if token_count > 220:
        notes.append("Large chunk: more context but may add retrieval noise.")
    if text.count("Section") > 1:
        notes.append("Crosses multiple sections/headings.")
    if text.count("\n") == 0 and len(text) > 350:
        notes.append("Looks flattened; source structure may be weakened.")
    if re.search(r"\b(and|or|with|including)$", text.strip(), re.I):
        notes.append("Ends mid-thought; overlap may help.")
    return notes


def sparse_vector(text: str) -> dict[str, float]:
    counts = Counter(tokenize(text))
    total = sum(counts.values()) or 1
    return {k: v / total for k, v in counts.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


# -------------------------
# Extraction
# -------------------------

def extract_text_txt(path: Path) -> list[SourceBlock]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [SourceBlock(path.name, str(path), None, "text", None, text, False)]


def extract_text_docx(path: Path) -> list[SourceBlock]:
    doc = Document(str(path))
    paras = [p.text for p in doc.paragraphs if normalize_whitespace(p.text)]
    text = "\n\n".join(paras)
    return [SourceBlock(path.name, str(path), None, "docx", None, text, False)]


def extract_text_pdf(path: Path, force_ocr: bool = False, ocr_on_low_text: bool = True) -> list[SourceBlock]:
    blocks: list[SourceBlock] = []
    pdf = fitz.open(str(path))
    pages_needing_ocr: list[int] = []

    for page_index, page in enumerate(pdf, start=1):
        text = page.get_text("text")
        normalized = normalize_whitespace(text)
        use_ocr = force_ocr or (ocr_on_low_text and len(normalized) < 40)

        if use_ocr:
            pages_needing_ocr.append(page_index)
        else:
            blocks.append(SourceBlock(path.name, str(path), page_index, "pdf_page", None, text, False))

    if pages_needing_ocr:
        pdf_bytes = path.read_bytes()
        images = convert_from_bytes(
            pdf_bytes,
            dpi=200,
            first_page=min(pages_needing_ocr),
            last_page=max(pages_needing_ocr),
        )
        by_page = {idx: img for idx, img in enumerate(images, start=min(pages_needing_ocr))}

        blocks = [b for b in blocks if b.page not in set(pages_needing_ocr)]

        for page_index in pages_needing_ocr:
            image = by_page.get(page_index)
            text = pytesseract.image_to_string(image) if image is not None else ""
            blocks.append(SourceBlock(path.name, str(path), page_index, "pdf_page", None, text, True))

    blocks.sort(key=lambda b: (b.page or 0, b.file_name))
    return blocks


def split_headings_within_blocks(blocks: list[SourceBlock]) -> list[SourceBlock]:
    out: list[SourceBlock] = []
    current_heading: str | None = None

    for block in blocks:
        text = block.text.replace("\r", "")
        lines = [line.rstrip() for line in text.splitlines()]
        buffer: list[str] = []

        for line in lines:
            if detect_heading(line):
                body = "\n".join(buffer).strip()
                if body:
                    out.append(
                        SourceBlock(
                            block.file_name,
                            block.file_path,
                            block.page,
                            block.block_type,
                            current_heading,
                            body,
                            block.used_ocr,
                        )
                    )
                    buffer = []
                current_heading = normalize_whitespace(line)
            else:
                buffer.append(line)

        body = "\n".join(buffer).strip()
        if body:
            out.append(
                SourceBlock(
                    block.file_name,
                    block.file_path,
                    block.page,
                    block.block_type,
                    current_heading,
                    body,
                    block.used_ocr,
                )
            )

    return out


def extract_file(path: Path, force_ocr: bool, ocr_on_low_text: bool) -> list[SourceBlock]:
    suffix = path.suffix.lower()

    if suffix in {".txt", ".md", ".csv"}:
        blocks = extract_text_txt(path)
    elif suffix == ".docx":
        blocks = extract_text_docx(path)
    elif suffix == ".pdf":
        blocks = extract_text_pdf(path, force_ocr=force_ocr, ocr_on_low_text=ocr_on_low_text)
    else:
        return []

    return split_headings_within_blocks(blocks)


def gather_files(root: Path) -> list[Path]:
    allowed = {".pdf", ".docx", ".txt", ".md", ".csv"}
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed]


# -------------------------
# Chunking strategies
# -------------------------

def fixed_chunks(blocks: list[SourceBlock], chunk_size: int, overlap: int) -> list[Chunk]:
    items = []
    for idx, block in enumerate(blocks):
        heading = f"{block.heading}\n" if block.heading else ""
        text = f"{heading}{block.text}".strip()
        for sent in sentence_split(text):
            items.append((idx, block, sent))

    flat: list[tuple[int, SourceBlock, str]] = []
    for i, b, s in items:
        for w in s.split():
            flat.append((i, b, w))

    chunks: list[Chunk] = []
    start = 0
    chunk_id = 1

    if chunk_size <= 0:
        return []

    overlap = max(0, min(overlap, chunk_size - 1))

    while start < len(flat):
        end = min(start + chunk_size, len(flat))
        slice_ = flat[start:end]
        text = " ".join(w for _, _, w in slice_)
        if not text.strip():
            break

        file_name = slice_[0][1].file_name
        heading = slice_[0][1].heading
        pages = sorted({s[1].page for s in slice_ if s[1].page is not None})
        token_count = len(text.split())

        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                strategy="fixed",
                file_name=file_name,
                heading=heading,
                pages=pages,
                start_block=slice_[0][0],
                end_block=slice_[-1][0],
                text=text,
                token_count=token_count,
                quality_notes=infer_quality_notes(text, token_count),
            )
        )

        if end == len(flat):
            break

        start = end - overlap
        chunk_id += 1

    return chunks


def materialize_chunk(items: list[tuple[int, SourceBlock, str]], chunk_id: int, strategy: str) -> Chunk:
    text = "\n\n".join(part for _, _, part in items if normalize_whitespace(part))
    first = items[0][1]
    pages = sorted({b.page for _, b, _ in items if b.page is not None})
    token_count = len(tokenize(text))

    return Chunk(
        chunk_id=chunk_id,
        strategy=strategy,
        file_name=first.file_name,
        heading=first.heading,
        pages=pages,
        start_block=items[0][0],
        end_block=items[-1][0],
        text=text,
        token_count=token_count,
        quality_notes=infer_quality_notes(text, token_count),
    )


def paragraph_chunks(blocks: list[SourceBlock], max_tokens: int, overlap_paragraphs: int) -> list[Chunk]:
    paras: list[tuple[int, SourceBlock, str]] = []

    for idx, block in enumerate(blocks):
        base = (f"{block.heading}\n" if block.heading else "") + block.text
        for para in paragraph_split(base):
            paras.append((idx, block, para))

    chunks: list[Chunk] = []
    buf: list[tuple[int, SourceBlock, str]] = []
    chunk_id = 1

    for item in paras:
        candidate = buf + [item]
        token_count = len(tokenize("\n\n".join(x[2] for x in candidate)))

        if buf and token_count > max_tokens:
            chunks.append(materialize_chunk(buf, chunk_id, "paragraph"))
            chunk_id += 1
            buf = buf[-overlap_paragraphs:] if overlap_paragraphs > 0 else []

        buf.append(item)

    if buf:
        chunks.append(materialize_chunk(buf, chunk_id, "paragraph"))

    return chunks


def heading_chunks(blocks: list[SourceBlock], max_tokens: int) -> list[Chunk]:
    groups: dict[tuple[str, str | None], list[tuple[int, SourceBlock]]] = {}
    ordered_keys: list[tuple[str, str | None]] = []

    for idx, block in enumerate(blocks):
        key = (block.file_name, block.heading)
        if key not in groups:
            groups[key] = []
            ordered_keys.append(key)
        groups[key].append((idx, block))

    chunks: list[Chunk] = []
    chunk_id = 1

    for key in ordered_keys:
        entries = groups[key]
        current: list[tuple[int, SourceBlock, str]] = []

        for idx, block in entries:
            text = block.text.strip()
            candidate = current + [(idx, block, text)]
            token_count = len(tokenize("\n\n".join(x[2] for x in candidate)))

            if current and token_count > max_tokens:
                chunks.append(materialize_chunk(current, chunk_id, "heading"))
                chunk_id += 1
                current = []

            current.append((idx, block, text))

        if current:
            chunks.append(materialize_chunk(current, chunk_id, "heading"))
            chunk_id += 1

    return chunks


def sentence_chunks(blocks: list[SourceBlock], max_tokens: int, overlap_sentences: int) -> list[Chunk]:
    sents: list[tuple[int, SourceBlock, str]] = []

    for idx, block in enumerate(blocks):
        base = (f"{block.heading}. " if block.heading else "") + block.text
        for sent in sentence_split(base):
            sents.append((idx, block, sent))

    chunks: list[Chunk] = []
    buf: list[tuple[int, SourceBlock, str]] = []
    chunk_id = 1

    for item in sents:
        candidate = buf + [item]
        token_count = len(tokenize(" ".join(x[2] for x in candidate)))

        if buf and token_count > max_tokens:
            chunks.append(materialize_chunk(buf, chunk_id, "sentence"))
            chunk_id += 1
            buf = buf[-overlap_sentences:] if overlap_sentences > 0 else []

        buf.append(item)

    if buf:
        chunks.append(materialize_chunk(buf, chunk_id, "sentence"))

    return chunks


def hybrid_chunks(blocks: list[SourceBlock], max_tokens: int, overlap_sentences: int) -> list[Chunk]:
    out: list[Chunk] = []
    chunk_id = 1
    grouped: dict[str, list[SourceBlock]] = {}

    for b in blocks:
        grouped.setdefault(b.file_name, []).append(b)

    for _, file_blocks in grouped.items():
        h_chunks = heading_chunks(file_blocks, max_tokens=max_tokens)

        if len(h_chunks) == 1 and h_chunks[0].token_count > max_tokens:
            tmp = sentence_chunks(file_blocks, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
            for c in tmp:
                c.strategy = "hybrid"
                c.chunk_id = chunk_id
                out.append(c)
                chunk_id += 1
        else:
            for c in h_chunks:
                c.strategy = "hybrid"
                c.chunk_id = chunk_id
                out.append(c)
                chunk_id += 1

    return out


def create_chunks(blocks: list[SourceBlock], strategy: str, chunk_size: int, overlap: int) -> list[Chunk]:
    if strategy == "fixed":
        return fixed_chunks(blocks, chunk_size, overlap)
    if strategy == "sentence":
        return sentence_chunks(blocks, chunk_size, overlap)
    if strategy == "paragraph":
        return paragraph_chunks(blocks, chunk_size, overlap)
    if strategy == "heading":
        return heading_chunks(blocks, chunk_size)
    if strategy == "hybrid":
        return hybrid_chunks(blocks, chunk_size, overlap)
    raise ValueError(f"Unknown strategy: {strategy}")


# -------------------------
# Serialization
# -------------------------

def serialize_block(block: SourceBlock, idx: int) -> dict[str, Any]:
    return {
        "block_index": idx,
        "file_name": block.file_name,
        "page": block.page,
        "heading": block.heading,
        "block_type": block.block_type,
        "used_ocr": block.used_ocr,
        "text": block.text[:3000],
        "token_count": len(tokenize(block.text)),
    }


def serialize_chunk(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "strategy": chunk.strategy,
        "file_name": chunk.file_name,
        "heading": chunk.heading,
        "pages": chunk.pages,
        "start_block": chunk.start_block,
        "end_block": chunk.end_block,
        "token_count": chunk.token_count,
        "quality_notes": chunk.quality_notes,
        "text": chunk.text[:5000],
    }


# -------------------------
# Routes
# -------------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html")


@app.post("/api/analyze")
async def analyze(
    request: Request,
    files: list[UploadFile] = File(default=[]),
    strategy: str = Form("hybrid"),
    chunk_size: int = Form(120),
    overlap: int = Form(1),
    query: str = Form(""),
    force_ocr: bool = Form(False),
    ocr_on_low_text: bool = Form(True),
) -> JSONResponse:
    session_dir = Path(tempfile.mkdtemp(prefix="chunklab_", dir=str(WORKSPACE_DIR)))

    try:
        saved_files: list[Path] = []

        for up in files:
            if not up.filename:
                continue

            safe_name = Path(up.filename)
            target = session_dir / safe_name
            target.parent.mkdir(parents=True, exist_ok=True)

            content = await up.read()
            target.write_bytes(content)
            saved_files.append(target)

        if len(saved_files) == 1 and saved_files[0].suffix.lower() == ".zip":
            zip_path = saved_files[0]
            unzip_dir = session_dir / "unzipped"
            unzip_dir.mkdir(exist_ok=True)

            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(unzip_dir)

            root = unzip_dir
        else:
            root = session_dir

        doc_files = gather_files(root)

        all_blocks: list[SourceBlock] = []
        extraction_summary: list[dict[str, Any]] = []

        for path in doc_files:
            file_blocks = extract_file(path, force_ocr=force_ocr, ocr_on_low_text=ocr_on_low_text)
            all_blocks.extend(file_blocks)
            extraction_summary.append(
                {
                    "file_name": path.name,
                    "relative_path": str(path.relative_to(root)),
                    "block_count": len(file_blocks),
                    "ocr_blocks": sum(1 for b in file_blocks if b.used_ocr),
                    "pages": sorted({b.page for b in file_blocks if b.page is not None}),
                }
            )

        chunks = create_chunks(all_blocks, strategy, chunk_size, overlap)

        retrieval = []
        if query.strip():
            qv = sparse_vector(query)
            scored = []
            for chunk in chunks:
                score = cosine(qv, sparse_vector(chunk.text))
                scored.append((score, chunk))
            scored.sort(key=lambda x: x[0], reverse=True)

            retrieval = [
                {
                    "score": round(score, 4),
                    **serialize_chunk(chunk),
                }
                for score, chunk in scored[:8]
            ]

        response = {
            "summary": {
                "files_found": len(doc_files),
                "source_blocks": len(all_blocks),
                "chunks_created": len(chunks),
                "strategy": strategy,
                "chunk_size": chunk_size,
                "overlap": overlap,
            },
            "extraction": extraction_summary,
            "blocks": [serialize_block(b, idx) for idx, b in enumerate(all_blocks)],
            "chunks": [serialize_chunk(c) for c in chunks],
            "retrieval": retrieval,
        }

        return JSONResponse(response)

    finally:
        shutil.rmtree(session_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8010, reload=True)