# Document Question Answering System (RAG)

This project is a simple Retrieval-Augmented Generation system for asking questions over custom documents. It now works directly with the Open RAGBench data placed inside `data/open_ragbench`.

The default implementation is offline-first and beginner-friendly. It uses a small TF-IDF vector store saved to `vector_store/rag_index.pkl`, so it can run without downloading embedding or language-model weights.

## Project Structure

```text
RAG_Project/
|-- data/
|   `-- open_ragbench/     # Hugging Face Open RAGBench dataset
|-- src/
|   |-- ingest.py          # Document loading and chunking
|   |-- retrieve.py        # TF-IDF vector store and retrieval
|   |-- generate.py        # Grounded answer generation
|   `-- app.py             # CLI entry point
|-- vector_store/          # Saved index artifacts
|-- requirements.txt
`-- README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`pypdf` is only required for reading PDFs. Text, Markdown, and bundled JSON documents use the Python standard library.

## Data Folder

For Open RAGBench, the expected path is:

```text
data/
`-- open_ragbench/
    `-- pdf/
        `-- arxiv/
            |-- corpus/
            |   |-- 2401.01872v2.json
            |   `-- ...
            |-- queries.json
            |-- answers.json
            `-- qrels.json
```

The app automatically indexes `data/open_ragbench/pdf/arxiv/corpus` when that folder exists.

For your own custom documents, pass a folder or file with `--documents`:

```bash
python src/app.py --documents data/my_notes --rebuild --query "Summarize the document"
```

## Run

Index Open RAGBench documents and ask one question:

```bash
python src/app.py --rebuild --query "What is the main idea of the document?"
```

By default, the app indexes the first 25 corpus files for a quick run. To index the full Open RAGBench corpus:

```bash
python src/app.py --rebuild --max-files 0 --query "What is the main idea of the document?"
```

Ask another question using the saved index:

```bash
python src/app.py --query "What are the key findings?"
```

Run interactively:

```bash
python src/app.py --interactive
```

Show example Open RAGBench questions:

```bash
python src/app.py --sample-queries 5
```

## How It Works

1. `ingest.py` loads PDFs, text files, Markdown files, or supported JSON documents.
2. Text is split into overlapping chunks.
3. `retrieve.py` converts chunks into normalized TF-IDF vectors and stores them locally.
4. The user question is vectorized with the same vocabulary.
5. The system retrieves the top matching chunks by cosine similarity.
6. `generate.py` produces a concise grounded answer and lists the sources used.

## Optional Local LLM Generation

By default, answer generation is extractive so the project works offline. If you already have a Hugging Face seq2seq model cached locally, you can enable it:

```bash
pip install transformers torch
set RAG_GENERATION_MODEL=google/flan-t5-small
python src/app.py --query "Summarize the document."
```

The code uses `local_files_only=True`, so it will not download model files automatically.

## Useful Options

```bash
python src/app.py --help
```

Common flags:

- `--rebuild`: rebuild the vector store
- `--top-k 5`: retrieve more chunks
- `--chunk-size 220`: use larger chunks
- `--overlap 50`: use more overlap between chunks
- `--max-files 50`: index more files from the selected folder
- `--max-files 0`: index all available files
- `--documents path/to/folder`: index a custom folder or file
- `--sample-queries 5`: print example Open RAGBench questions
