"""
Task 2: High-Performance Retrieval-Augmented QA

A high-performance RAG system that:
- Ingests 50MB+ PDFs with optimized chunking
- Provides fast retrieval with latency measurement
- Generates answers with inline citations
- Includes comprehensive evaluation suite
- Offers REST API for QA operations
"""

from .task2 import RAGSystem, app

__all__ = [
    'RAGSystem',
    'app'
]
