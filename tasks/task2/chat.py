#!/usr/bin/env python3

import os
import sys
import time
import requests
from typing import List, Dict, Any, Tuple

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'common'))

from db_utils import get_chroma_client, load_config
from embedding_utils import embed_texts, calculate_cost
from chat_utils import make_chat_api_call, create_rag_prompt, extract_citations_from_answer, format_citations
from text_utils import create_context_with_citations


class RAGChat:
    def __init__(self, collection_name: str = "rag_documents"):
        self.collection_name = collection_name
        self.client = get_chroma_client()
        self.api_key, self.base_url, self.api_version, self.deployment_name = load_config()
        
        try:
            self.collection = self.client.get_collection(collection_name)
            print(f"Loaded collection with {self.collection.count()} chunks")
        except ValueError:
            print(f"Collection '{collection_name}' not found. Please run ingest.py first.")
            sys.exit(1)
    
    def search_documents(self, query: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        start_time = time.time()
        query_embeddings = embed_texts([query])
        if not query_embeddings:
            return [], {"total_time_ms": (time.time() - start_time) * 1000}
        
        results = self.collection.query(
            query_embeddings=query_embeddings,
            n_results=top_k,
            include=['documents', 'metadatas', 'distances']
        )
        
        chunks = []
        if results['documents']:
            for i in range(len(results['documents'][0])):
                chunks.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'similarity_score': 1 - results['distances'][0][i]
                })
        
        retrieval_time_ms = (time.time() - start_time) * 1000
        return chunks, {"total_time_ms": retrieval_time_ms}
    
    def generate_answer(self, query: str, chunks: List[Dict[str, Any]], max_tokens: int = 500) -> Dict[str, Any]:
        if not chunks:
            return {
                "answer": "I couldn't find relevant information to answer your question.",
                "citations": [],
                "confidence": 0.0,
                "latency_ms": 0.0,
                "tokens_used": 0,
                "cost": 0.0
            }
        
        context = create_context_with_citations(chunks)
        prompt = create_rag_prompt(query, context, max_tokens)
        
        try:
            answer, prompt_tokens, completion_tokens, latency_ms = make_chat_api_call(
                self.api_key, self.base_url, self.deployment_name, self.api_version,
                [{"role": "user", "content": prompt}],
                max_tokens=min(max_tokens, 200),
                temperature=0.1,
                stream=False
            )
            
            citation_numbers = extract_citations_from_answer(answer)
            citations = [chunks[c-1]['metadata'].get('source', f"Chunk {c}") for c in citation_numbers if 0 < c <= len(chunks)]
            confidence = min(1.0, len(citations) / 3.0 + len(answer.split()) / 100.0)
            cost = calculate_cost(prompt_tokens, completion_tokens)
            
        except Exception as e:
            print(f"Error generating answer: {e}")
            answer = "I couldn't generate an answer due to an error."
            citations = []
            confidence = 0.0
            tokens_used = 0
            cost = 0.0
            latency_ms = 0.0
        
        return {
            "answer": answer,
            "citations": citations,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "tokens_used": prompt_tokens + completion_tokens,
            "cost": cost
        }
    
    def ask_question(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """Ask a question and get a complete answer."""
        print(f"\nQuestion: {query}")
        print("Searching documents...")
        
        # Search for relevant documents
        chunks, retrieval_metrics = self.search_documents(query, top_k)
        
        if not chunks:
            print("No relevant documents found.")
            return {
                "query": query,
                "answer": "I couldn't find relevant information to answer your question.",
                "citations": [],
                "confidence": 0.0,
                "retrieval_time_ms": retrieval_metrics["total_time_ms"],
                "generation_time_ms": 0.0,
                "total_time_ms": retrieval_metrics["total_time_ms"],
                "tokens_used": 0,
                "cost": 0.0
            }
        
        print(f"Found {len(chunks)} relevant chunks")
        
        # Generate answer
        print("Generating answer...")
        answer_data = self.generate_answer(query, chunks)
        
        total_time_ms = retrieval_metrics["total_time_ms"] + answer_data["latency_ms"]
        
        # Display results
        print(f"\nAnswer: {answer_data['answer']}")
        print(f"Sources: {format_citations(answer_data['citations'])}")
        print(f"Confidence: {answer_data['confidence']:.3f}")
        print(f"Retrieval time: {retrieval_metrics['total_time_ms']:.1f}ms")
        print(f"Generation time: {answer_data['latency_ms']:.1f}ms")
        print(f"Total time: {total_time_ms:.1f}ms")
        print(f"Meets 300ms requirement: {'YES' if total_time_ms <= 300 else 'NO'}")
        
        return {
            "query": query,
            "answer": answer_data['answer'],
            "citations": answer_data['citations'],
            "confidence": answer_data['confidence'],
            "retrieval_time_ms": retrieval_metrics["total_time_ms"],
            "generation_time_ms": answer_data["latency_ms"],
            "total_time_ms": total_time_ms,
            "tokens_used": answer_data["tokens_used"],
            "cost": answer_data["cost"]
        }
    
    def interactive_chat(self):
        """Start interactive chat session."""
        print("\n" + "="*60)
        print("RAG CHAT INTERFACE")
        print("="*60)
        print("Ask questions about the ingested documents.")
        print("Type 'quit' or 'exit' to stop.")
        print("Type 'help' for available commands.")
        print("="*60)
        
        while True:
            try:
                query = input("\nYour question: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if query.lower() == 'help':
                    print("\nAvailable commands:")
                    print("  help - Show this help message")
                    print("  quit/exit/q - Exit the chat")
                    print("  stats - Show collection statistics")
                    print("  Any other text - Ask a question")
                    continue
                
                if query.lower() == 'stats':
                    count = self.collection.count()
                    print(f"\nCollection statistics:")
                    print(f"  Total chunks: {count}")
                    print(f"  Collection name: {self.collection_name}")
                    continue
                
                if not query:
                    continue
                
                # Ask the question
                self.ask_question(query)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")


def main():
    """Main function for chat interface."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Interactive RAG Chat Interface")
    parser.add_argument("--collection", default="rag_documents",
                       help="ChromaDB collection name")
    args = parser.parse_args()
    
    try:
        chat = RAGChat(args.collection)
        chat.interactive_chat()
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure to run ingest.py first to create the database.")


if __name__ == "__main__":
    main()
