# RAG Project

A Retrieval-Augmented Generation (RAG) pipeline that processes documents, chunks text, builds a FAISS vector index, and enables semantic search/retrieval.

## Files

| File | Description |
|------|-------------|
| `chunk.py` | Script to chunk documents into pieces for embedding |
| `chunk_0.txt` | Chunked text output (chunk 0) |
| `chunk_1.txt` | Chunked text output (chunk 1) |
| `faiss_index.bin` | FAISS vector index for semantic search |
| `reg & class models.txt` | Notes on regression and classification models |
| `Principles of Statistics.pdf` | Source PDF document |

## Usage

1. Run `chunk.py` to process and chunk your documents
2. Load `faiss_index.bin` for semantic retrieval

## Requirements

- Python 3.8+
- `faiss-cpu` or `faiss-gpu`
- `numpy`
- `sentence-transformers` (or similar embedding library)

## Setup

```bash
pip install faiss-cpu sentence-transformers numpy
python chunk.py
```
