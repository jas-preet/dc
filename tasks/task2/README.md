# Task 2: High-Performance Retrieval-Augmented QA

A high-performance RAG system that ingests large PDFs, provides fast retrieval, and generates answers with citations.

## Structure

```
task2/
├── __init__.py          # Package exports
├── ingest.py            # PDF ingestion with PyMuPDF + ChromaDB
├── retrieval.py         # Fast similarity search with metrics
├── answer.py            # Answer generation with inline citations
├── qa_server.py         # FastAPI REST API for QA
├── eval.py              # Comprehensive evaluation suite
├── utils.py             # Helper functions (timing, chunking, etc.)
└── test_rag.py          # Test script for the complete pipeline
```

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r ../../../requirements.txt
   ```

2. **Set up environment:**
   Create `.env` file with Azure OpenAI credentials:
   ```
   AZURE_OPENAI_API_KEY_41=your_key
   AZURE_OPENAI_ENDPOINT_41=your_endpoint
   OPENAI_API_VERSION_41=2024-12-01-preview
   AZURE_OPENAI_DEPLOYMENT_NAME_41=gpt-4.1
   ```

3. **Test the system:**
   ```bash
   python test_rag.py
   ```

4. **Start the QA server:**
   ```bash
   python qa_server.py
   ```
   Then visit http://localhost:8000/docs for API documentation.

## Usage Examples

### Document Ingestion
```python
from ingest import DocumentIngester

ingester = DocumentIngester()
result = ingester.ingest_pdf("path/to/large.pdf", chunk_size=1000, overlap=200)
```

### Question Answering
```python
from retrieval import RetrievalEngine
from answer import AnswerGenerator

# Retrieve relevant chunks
engine = RetrievalEngine()
chunks, metrics = engine.retrieve("What is the One Ring?", top_k=5)

# Generate answer with citations
generator = AnswerGenerator()
answer_data = generator.generate_answer("What is the One Ring?", chunks)
```

### Evaluation
```python
from eval import RAGEvaluator

evaluator = RAGEvaluator()
results = evaluator.run_full_evaluation(top_k=5)
```

## Performance Features

- **Fast PDF processing** with PyMuPDF
- **Optimized chunking** with smart boundaries
- **Batch embedding generation** to avoid rate limits
- **Latency tracking** for all operations
- **Comprehensive evaluation** with 20+ test questions
- **REST API** with FastAPI for easy integration

## Shared Utilities

Common database and embedding utilities are shared between Task 1 and Task 2:
- `tasks/common/db_utils.py` - ChromaDB and OpenAI client setup
- `tasks/common/embedding_utils.py` - Embedding generation and cost calculation
