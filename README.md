# Document Question Answering System using RAG

This project is a simple internship-style document question answering system built with Retrieval-Augmented Generation (RAG). I built it to answer questions from academic documents by first finding the most relevant parts of the text and then forming an answer from those parts.

The system works offline and stays beginner-friendly. It uses a small local TF-IDF index, so it does not need heavy model downloads to run.

## What this project does

This project can:

- read documents from the folder data/open_ragbench/pdf/arxiv/corpus
- split long documents into smaller chunks
- store those chunks in a local search index
- retrieve the most relevant chunks for a question
- generate a grounded answer with source references

## Why I built it

During my internship, I wanted to create a small system that could search inside documents and answer questions in a practical way. This project helped me understand the basic flow of RAG in a simple and explainable manner.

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

The project uses standard Python libraries for text and JSON files. The only extra package needed for PDF support is pypdf.

## Data folder

The default dataset path used by the app is:

```text
data/open_ragbench/pdf/arxiv/corpus
```

The app automatically uses this folder when it exists.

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

- ingest.py: loads documents and splits them into chunks
- retrieve.py: creates the local TF-IDF search index
- generate.py: turns retrieved context into a readable answer
- app.py: connects everything together and runs the CLI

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

## Note for viva/interview

This project is easy to explain because the flow is simple:

- first find relevant information
- then use that information to answer the question

That is the core idea of RAG, and this project shows it in a small, practical way.
