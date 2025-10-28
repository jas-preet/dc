#!/usr/bin/env python3

import os
import sys
import time
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'common'))

from db_utils import get_chroma_client, load_config
from embedding_utils import embed_texts
from text_utils import extract_keywords


class RAGEvaluator:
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
    
    def load_questions(self, questions_file: str) -> List[Dict[str, Any]]:
        try:
            with open(questions_file, 'r') as f:
                questions_data = json.load(f)
            
            if isinstance(questions_data, list):
                return questions_data
            elif isinstance(questions_data, dict) and 'questions' in questions_data:
                return questions_data['questions']
            else:
                print("Invalid JSON format. Expected list of questions or dict with 'questions' key.")
                return []
        
        except FileNotFoundError:
            print(f"Questions file '{questions_file}' not found.")
            return []
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON file: {e}")
            return []
    
    def search_documents(self, query: str, top_k: int = 5) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """Search for relevant documents."""
        start_time = time.time()
        
        # Generate query embedding
        query_embeddings = embed_texts([query])
        if not query_embeddings:
            return [], {"total_time_ms": (time.time() - start_time) * 1000}
        
        # Search in ChromaDB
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
    
    def evaluate_retrieval_accuracy(self, questions: List[Dict[str, Any]], top_k: int = 5) -> Dict[str, Any]:
        """Evaluate retrieval accuracy for all questions."""
        print(f"Evaluating retrieval accuracy on {len(questions)} questions...")
        
        results = []
        total_retrieval_time = 0.0
        under_300ms_count = 0
        
        for i, question_data in enumerate(questions):
            question = question_data.get('question', '')
            expected_keywords = question_data.get('expected_keywords', [])
            expected_sources = question_data.get('expected_sources', [])
            
            print(f"\n{i+1}/{len(questions)}: {question}")
            
            chunks, retrieval_metrics = self.search_documents(question, top_k)
            total_retrieval_time += retrieval_metrics["total_time_ms"]
            
            if retrieval_metrics["total_time_ms"] <= 300:
                under_300ms_count += 1
            
            relevance_score = 0.0
            keyword_matches = 0
            source_matches = 0
            
            if chunks:
                chunk_texts = [chunk['text'].lower() for chunk in chunks]
                for keyword in expected_keywords:
                    if any(keyword.lower() in text for text in chunk_texts):
                        keyword_matches += 1
                
                chunk_sources = [chunk['metadata'].get('source', '').lower() for chunk in chunks]
                for source in expected_sources:
                    if any(source.lower() in chunk_source for chunk_source in chunk_sources):
                        source_matches += 1
                
                if expected_keywords:
                    keyword_score = keyword_matches / len(expected_keywords)
                else:
                    keyword_score = 0.0
                
                if expected_sources:
                    source_score = source_matches / len(expected_sources)
                else:
                    source_score = 0.0
                
                relevance_score = (keyword_score + source_score) / 2
            
            result = {
                "question": question,
                "chunks_retrieved": len(chunks),
                "retrieval_time_ms": retrieval_metrics["total_time_ms"],
                "relevance_score": relevance_score,
                "keyword_matches": keyword_matches,
                "source_matches": source_matches,
                "expected_keywords": expected_keywords,
                "expected_sources": expected_sources,
                "meets_300ms": retrieval_metrics["total_time_ms"] <= 300
            }
            
            results.append(result)
            
            print(f"  Retrieved: {len(chunks)} chunks")
            print(f"  Time: {retrieval_metrics['total_time_ms']:.1f}ms")
            print(f"  Relevance: {relevance_score:.3f}")
            print(f"  Keywords matched: {keyword_matches}/{len(expected_keywords)}")
            print(f"  Sources matched: {source_matches}/{len(expected_sources)}")
        
        avg_retrieval_time = total_retrieval_time / len(questions) if questions else 0
        avg_relevance = sum(r['relevance_score'] for r in results) / len(results) if results else 0
        questions_with_good_retrieval = sum(1 for r in results if r['relevance_score'] >= 0.5)
        speed_success_rate = under_300ms_count / len(questions) if questions else 0
        
        overall_metrics = {
            "total_questions": len(questions),
            "avg_retrieval_time_ms": avg_retrieval_time,
            "avg_relevance_score": avg_relevance,
            "questions_with_good_retrieval": questions_with_good_retrieval,
            "speed_success_rate": speed_success_rate,
            "under_300ms_count": under_300ms_count
        }
        
        return {
            "overall_metrics": overall_metrics,
            "question_results": results
        }
    
    def run_evaluation(self, questions_file: str, top_k: int = 5) -> Dict[str, Any]:
        """Run complete evaluation."""
        print("RAG EVALUATION")
        print("=" * 50)
        
        # Load questions
        questions = self.load_questions(questions_file)
        if not questions:
            return {"error": "No questions loaded"}
        
        print(f"Loaded {len(questions)} questions from {questions_file}")
        
        # Run evaluation
        evaluation_results = self.evaluate_retrieval_accuracy(questions, top_k)
        
        # Print summary
        metrics = evaluation_results["overall_metrics"]
        print(f"\nEVALUATION SUMMARY")
        print("=" * 50)
        print(f"Questions evaluated: {metrics['total_questions']}")
        print(f"Average retrieval time: {metrics['avg_retrieval_time_ms']:.1f}ms")
        print(f"Average relevance score: {metrics['avg_relevance_score']:.3f}")
        print(f"Questions with good retrieval: {metrics['questions_with_good_retrieval']}")
        print(f"Speed success rate (≤300ms): {metrics['speed_success_rate']:.1%}")
        print(f"Queries under 300ms: {metrics['under_300ms_count']}/{metrics['total_questions']}")
        
        return evaluation_results
    
    def save_results(self, results: Dict[str, Any], output_file: str = "evaluation_results.json"):
        """Save evaluation results to file."""
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_file}")


def create_sample_questions_file(filename: str = "sample_questions.json"):
    """Create a sample questions file for testing."""
    sample_questions = [
        {
            "question": "What is the main character in Anna Karenina?",
            "expected_keywords": ["anna", "karenina", "character", "main"],
            "expected_sources": ["anna", "karenina"]
        },
        {
            "question": "Who is Captain Ahab in Moby Dick?",
            "expected_keywords": ["captain", "ahab", "moby", "dick"],
            "expected_sources": ["moby", "dick"]
        },
        {
            "question": "What is Pride and Prejudice about?",
            "expected_keywords": ["pride", "prejudice", "elizabeth", "darcy"],
            "expected_sources": ["pride", "prejudice"]
        },
        {
            "question": "What happens in The Fellowship of the Ring?",
            "expected_keywords": ["fellowship", "ring", "frodo", "gandalf"],
            "expected_sources": ["fellowship", "ring"]
        },
        {
            "question": "What is the theme of War and Peace?",
            "expected_keywords": ["war", "peace", "theme", "napoleon"],
            "expected_sources": ["war", "peace"]
        }
    ]
    
    with open(filename, 'w') as f:
        json.dump(sample_questions, f, indent=2)
    
    print(f"Sample questions file created: {filename}")


def main():
    """Main function for evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG System Evaluation")
    parser.add_argument("--questions", default="questions.json",
                       help="JSON file containing questions to evaluate")
    parser.add_argument("--collection", default="rag_documents",
                       help="ChromaDB collection name")
    parser.add_argument("--top-k", type=int, default=5,
                       help="Number of top documents to retrieve")
    parser.add_argument("--output", default="evaluation_results.json",
                       help="Output file for results")
    parser.add_argument("--create-sample", action="store_true",
                       help="Create a sample questions file")
    args = parser.parse_args()
    
    if args.create_sample:
        create_sample_questions_file(args.questions)
        return
    
    try:
        evaluator = RAGEvaluator(args.collection)
        results = evaluator.run_evaluation(args.questions, args.top_k)
        
        if "error" not in results:
            evaluator.save_results(results, args.output)
        else:
            print(f"Evaluation failed: {results['error']}")
    
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
