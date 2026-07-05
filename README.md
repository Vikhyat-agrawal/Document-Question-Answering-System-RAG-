# Document Question Answering System using RAG

This project is a compact example of a document question answering system built with Retrieval-Augmented Generation (RAG). It searches through academic documents, pulls out the most relevant passages, and uses that context to produce a response.

The workflow is designed to stay lightweight and fully offline. Instead of depending on large external services, it uses a local TF-IDF index, which keeps the setup simple and easy to run.

## What this project does

This project can:

- read documents from the folder data/open_ragbench/pdf/arxiv/corpus
- break long documents into smaller overlapping segments
- store those segments in a local search index
- find the most relevant pieces of text for a question
- generate answers that are grounded in the retrieved content

## Why this project was built

This project was created as a practical learning exercise for understanding how retrieval-augmented generation works in a simple setting. It provides a clear way to explore how document search and answer generation can be combined.

## Project workflow

1. Load documents from the dataset folder.
2. Split the text into smaller overlapping chunks.
3. Build a local TF-IDF index for retrieval.
4. Match the user question with the most relevant chunks.
5. Generate a final answer using the retrieved context.

## Project structure

```text
Document Question Answering System (RAG)/
|-- data/
|   `-- open_ragbench/
|       `-- pdf/
|           `-- arxiv/
|               `-- corpus/
|-- src/
|   |-- ingest.py
|   |-- retrieve.py
|   |-- generate.py
|   `-- app.py
|-- vector_store/
|-- requirements.txt
`-- README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The project uses standard Python libraries for handling text and JSON data. The only extra dependency needed for PDF support is pypdf.

## Data folder

The default dataset path used by the app is:

```text
data/open_ragbench/pdf/arxiv/corpus
```

The application automatically uses this folder when it is available.

## Run the project

### 1. Build the index and ask one question

```bash
python src/app.py --rebuild --query "What is the main idea of the document?"
```

### 2. Ask another question using the saved index

```bash
python src/app.py --query "What are the key findings?"
```

### 3. Run the app interactively

```bash
python src/app.py --interactive
```

### 4. See example questions from the dataset

```bash
python src/app.py --sample-queries 5
```

## Sample input and output

Example input:

```text
What is the main idea of the document?
```

Example output:

```text
Based on the retrieved documents, ...

Sources:
[1] document_name - source_file
```

## How the code is organized

- ingest.py: loads documents and splits them into smaller chunks
- retrieve.py: creates the local TF-IDF search index
- generate.py: turns retrieved context into a readable answer
- app.py: connects the workflow and runs the CLI

## Useful options

```bash
python src/app.py --help
```

Some useful flags:

- --rebuild: rebuild the index
- --top-k 5: retrieve more chunks
- --chunk-size 220: use larger chunks
- --overlap 50: add more overlap between chunks
- --max-files 0: index all available files
- --documents path/to/folder: use your own folder or file

## Note for viva or interview

This project is easy to explain because the flow is straightforward:

- first find the most relevant information
- then use that information to answer the question

That is the core idea behind RAG, and this project demonstrates it in a simple and practical way.
