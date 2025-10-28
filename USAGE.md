# Task Usage Guide

This document explains how to run Task 1 and Task 2.

## Prerequisites

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   Create a `.env` file in the project root with:
   ```
   AZURE_OPENAI_API_KEY_41=your_key
   AZURE_OPENAI_ENDPOINT_41=your_endpoint
   OPENAI_API_VERSION_41=2024-12-01-preview
   AZURE_OPENAI_DEPLOYMENT_NAME_41=gpt-4.1
   ```

## Task 1: Conversational Chat

A streaming chat interface with conversation memory using ChromaDB.

### Run Task 1:
```bash
cd tasks/task1
python chat.py
```

### What it does:
- Provides an interactive chat interface
- Streams responses from Azure OpenAI
- Persists conversation history in ChromaDB (last 10 messages)
- Displays cost and latency metrics
- Type `exit` or `quit` to leave

### Example Usage:
```
You: What is machine learning?
Assistant: Machine learning is a method of data analysis...
[stats] prompt=15 completion=45 cost=$0.00123 latency=234 ms

You: exit
```

---

## Task 2: Retrieval-Augmented Generation (RAG)

A high-performance RAG system that ingests PDFs and answers questions with citations.

### Step 1: Ingest PDFs

First, ingest your PDFs into ChromaDB:

```bash
cd tasks/task2
python ingest.py
```

**Options:**
- `--single-pdf`: Process only one PDF (for development/testing)
- Default: Processes all PDFs in `data/raw/`

**What it does:**
- Extracts text from PDFs
- Chunks text with sliding window
- Generates embeddings with rate limiting
- Stores in ChromaDB
- Checks if data already exists to avoid recreation

### Step 2: Ask Questions (Interactive Chat)

```bash
cd tasks/task2
python chat.py
```

**What it does:**
- Interactive chat interface
- Retrieves relevant chunks from your documents
- Generates answers with inline citations [1], [2], etc.
- Displays retrieval latency and source information

**Example:**
```
You: What is the One Ring?

Retrieving relevant chunks...
Found 5 relevant chunks

Generating answer...
Assistant: The One Ring is a powerful artifact in Middle-earth...

[Citations]
Source 1: The Fellowship of the Ring, Chapter 1
Source 2: The Fellowship of the Ring, Chapter 2
```

### Step 3: Evaluate Retrieval Accuracy

Create a `questions.json` file with your test questions:

```json
[
  {
    "question": "What is the One Ring?",
    "expected_keywords": ["ring", "power", "evil"],
    "expected_sources": ["The Fellowship of the Ring"]
  },
  {
    "question": "Who are the main characters?",
    "expected_keywords": ["Frodo", "Gandalf", "Bilbo"]
  }
]
```

Then run evaluation:

```bash
cd tasks/task2
python evaluate.py questions.json
```

**What it measures:**
- Top-K retrieval accuracy
- Average retrieval latency
- Keyword matching
- Source matching
- Overall performance metrics

---

## Project Structure

```
dc/
├── data/
│   ├── raw/           # PDF files to ingest
│   └── vecdb/         # ChromaDB storage
├── tasks/
│   ├── common/        # Shared utilities
│   ├── task1/         # Conversational chat
│   └── task2/         # RAG system
└── .env               # API keys
```

## Common Issues

### "Collection not found"
- Run `ingest.py` first before using `chat.py` or `evaluate.py`

### Rate limiting errors
- The system includes exponential backoff - it will retry automatically

### "No PDF files found"
- Ensure PDFs are in `data/raw/` directory

## Tips

1. **Development:** Use `--single-pdf` flag in `ingest.py` for faster testing
2. **Production:** Run full ingestion without the flag to process all PDFs
3. **Evaluation:** Create at least 20 questions in `questions.json` for comprehensive testing

