# Local RAG Pipeline

A local retrieval-augmented generation pipeline for answering questions from a PDF. The script extracts text with PyMuPDF, chunks it with spaCy, creates sentence-transformer embeddings, retrieves the most relevant chunks, and can generate an answer with a local Hugging Face language model.

## Project Files

- `local_rag_pipeline.py` - command-line RAG pipeline
- `nutrition.pdf` - source document used by default
- `requirements.txt` - Python dependencies
- `.env.example` - optional environment variable template

Generated embeddings are written to `text_chunks_and_embeddings_df.csv` and are ignored by Git.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you use a gated Hugging Face model, copy `.env.example` to `.env` and set `HF_TOKEN`, or authenticate with the Hugging Face CLI.

## Usage

Run retrieval only:

```powershell
python local_rag_pipeline.py --retrieval-only --query "What are macronutrients?"
```

Rebuild embeddings after changing the PDF or chunk settings:

```powershell
python local_rag_pipeline.py --rebuild --retrieval-only
```

Run full RAG answer generation:

```powershell
python local_rag_pipeline.py --query "What roles do macronutrients play in the body?"
```

You can override the PDF, embedding model, or language model:

```powershell
python local_rag_pipeline.py --pdf-path nutrition.pdf --embedding-model all-mpnet-base-v2 --llm-model google/gemma-2b-it
```

## Notes

- The first run downloads embedding and language models from Hugging Face.
- CPU-only full generation can be slow. Use `--retrieval-only` for a faster smoke test.
- `nutrition.pdf` is around 26 MB. If you prefer a smaller repository, remove it before pushing; the script can download the default public PDF when `--pdf-path` points to a missing file and `--pdf-url` is provided.

