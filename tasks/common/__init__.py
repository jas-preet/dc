"""
Common utilities used across different tasks.

This module provides shared functionality for:
- Database operations (ChromaDB)
- Embedding generation
- Chat API calls
- Text processing
- Configuration management
"""

from db_utils import get_chroma_client, get_openai_client, load_config, get_collection
from embedding_utils import embed_texts, calculate_cost, estimate_tokens
from chat_utils import (
    make_chat_api_call, print_chat_stats, create_rag_prompt, 
    extract_citations_from_answer, format_citations
)
from text_utils import (
    clean_text, create_sliding_window_chunks, create_paragraph_chunks,
    calculate_text_metrics, extract_keywords, create_context_with_citations
)

__all__ = [
    # Database utilities
    'get_chroma_client', 'get_openai_client', 'load_config', 'get_collection',
    # Embedding utilities
    'embed_texts', 'calculate_cost', 'estimate_tokens',
    # Chat utilities
    'make_chat_api_call', 'print_chat_stats', 'create_rag_prompt',
    'extract_citations_from_answer', 'format_citations',
    # Text utilities
    'clean_text', 'create_sliding_window_chunks', 'create_paragraph_chunks',
    'calculate_text_metrics', 'extract_keywords', 'create_context_with_citations'
]
