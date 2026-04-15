# Chunk Tuning Lab

<img width="1191" height="803" alt="Screenshot 2026-04-15 at 18 48 53" src="https://github.com/user-attachments/assets/c0ee5f94-f4a1-4114-8622-6f1e3d3c0a38" />


A local FastAPI-based lab to inspect how document chunking works before using the logic inside a larger RAG or AI document system.

## What it does

- Upload a folder, zip, or multiple files
- Supports PDF, DOCX, TXT, MD, CSV
- Extracts source text blocks
- Uses OCR fallback for low-text PDF pages
- Creates chunks with multiple strategies:
  - fixed
  - sentence
  - paragraph
  - heading-aware
  - hybrid
- Lets you inspect:
  - extracted source blocks
  - created chunks
  - retrieval ranking for a test query

## Why this exists

The goal is to tune chunking visually before copying the final chunking logic into another production project.

This helps answer questions like:

- Is extraction clean or broken?
- Is OCR needed?
- Are chunks too big?
- Are clauses being cut incorrectly?
- Which chunking strategy is best for this document type?

## Project structure

```bash
chunk_tuning_lab/
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── static/
├── templates/
│   └── index.html
├── uploads/
└── workspace/
