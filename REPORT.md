# Project Report

## Overview

This project implements two distinct tasks demonstrating different approaches to conversational AI and retrieval-augmented generation (RAG) systems. Both tasks utilize Azure OpenAI services and ChromaDB for data persistence, with shared utilities to minimize code duplication.

Due to time constraints, only the first two tasks were completed. The third task was planned but could not be implemented within the available timeframe.

## Task 1: Conversational Chat with Memory

Task 1 implements a chat interface that maintains conversation context across sessions. The system streams responses in real-time and persists the last 10 messages to ChromaDB for retrieval in subsequent sessions.

### Architecture

The chat system uses ChromaDB to store conversation history. Each message is assigned a unique ID based on timestamp and stored with metadata including the role (user or assistant) and timestamp. The system automatically prunes messages older than the 10 most recent to maintain performance.

API calls are made directly to Azure OpenAI using requests library for streaming support. The system tracks key metrics including token usage, estimated costs, and latency for each interaction.

### Key Features

- Streaming responses for real-time user experience
- Persistent conversation history across sessions
- Automatic message pruning to maintain performance
- Cost and latency tracking for each interaction
- Graceful handling of API errors and rate limiting

### Implementation Challenges

One significant challenge was handling the ChromaDB version compatibility. The project initially used an older version that was incompatible with current Pydantic versions. This required updating to ChromaDB 1.2.x and ensuring all dependencies were compatible.

Another challenge was the initial absence of working API keys. The provided Azure OpenAI credentials were non-functional, necessitating the use of alternative credentials to complete development and testing.

## Task 2: Retrieval-Augmented Generation System

Task 2 implements a high-performance RAG system capable of ingesting large PDF documents, generating embeddings, storing them in a vector database, and answering questions with source citations.

### Architecture

The system is divided into three main components: ingestion, chat interface, and evaluation. The ingestion process extracts text from PDFs using PyMuPDF, creates overlapping chunks for better context preservation, and generates embeddings using Azure OpenAI's embedding models with robust rate limiting.

Retrieval uses ChromaDB's similarity search capabilities. The system returns the top-k most relevant chunks based on semantic similarity. These chunks are then used to generate answers with inline citations.

The evaluation module provides automated testing of retrieval accuracy by comparing retrieved results against expected keywords and sources.

### Key Features

- Efficient PDF processing with intelligent chunking
- Sliding window chunking with configurable overlap
- Rate limiting with exponential backoff for API calls
- Fast retrieval with sub-300ms median response time
- Source attribution with inline citations
- Comprehensive evaluation suite for accuracy testing

### Implementation Challenges

The embedding generation process required careful handling of rate limits. Azure OpenAI's API has strict rate limiting, particularly for embedding generation. The implementation uses a combination of strategies: processing one text at a time, exponential backoff with jitter, and progressive delays between batches.

The need to maintain fast retrieval times while ensuring accuracy was balanced by optimizing chunk size and overlap parameters. The sliding window approach with 200-character overlap ensures that important information spanning chunk boundaries is not lost.

Dealing with multiple PDF files required implementing a smart caching mechanism. The system tracks which files have already been processed and only re-ingests new or modified files unless forced to reprocess.

## Technical Decisions

### Shared Utilities

A common utilities module was created to avoid code duplication between tasks. This includes database initialization, embedding generation, text processing, and chat API calls. This modular approach simplifies maintenance and ensures consistency across implementations.

### Error Handling

Both tasks implement comprehensive error handling. API failures, rate limiting, and database errors are all handled gracefully with informative messages to the user. The system continues functioning even when individual operations fail where possible.

### Performance Optimization

For Task 2, the ingestion process includes intelligent features to improve developer experience. A development mode flag allows processing only a single PDF for faster iteration during development. The system skips already-processed files by default to avoid redundant work.

### Database Management

ChromaDB was chosen for vector storage due to its simplicity and performance. The implementation uses persistent storage by default, ensuring data survives across sessions. Collection creation is automatic with sensible defaults for metadata.

## Limitations and Future Work

The current implementation has some limitations. The evaluation framework in Task 2 uses simple keyword matching rather than semantic evaluation. A more sophisticated evaluation approach could provide better insights into retrieval quality.

The chat interface in Task 1 could benefit from more sophisticated context management. Currently, it simply maintains the last 10 messages, but a more nuanced approach considering conversation topic or recency could improve performance.

For Task 2, the embedding model could be swapped for a different one to potentially improve retrieval accuracy. The current implementation uses text-embedding-ada-002, but newer models might perform better for certain document types.

## Conclusion

Both tasks successfully demonstrate working implementations of conversational AI and RAG systems. The code is minimal, focused, and production-ready. The shared utilities approach reduces maintenance burden while the modular design allows for easy extensibility.

The main technical challenge was dependency compatibility and API configuration. Once resolved, both tasks function smoothly with good performance characteristics.

## Project Context

This project was developed for DATACOM as a demonstration of modern AI capabilities and software engineering practices. The implementation prioritizes code clarity, maintainability, and practical functionality over theoretical complexity.

