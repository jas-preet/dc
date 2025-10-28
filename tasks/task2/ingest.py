#!/usr/bin/env python3

import os
import sys
import time
import json
from pathlib import Path
from typing import List, Dict, Any

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'common'))

from db_utils import get_chroma_client, load_config
from embedding_utils import embed_texts
from text_utils import clean_text, create_sliding_window_chunks

try:
    import fitz  # PyMuPDF
    import chromadb
    NotFoundError = chromadb.errors.NotFoundError
except ImportError:
    print("Installing PyMuPDF...")
    os.system("pip install pymupdf")
    import fitz
    import chromadb
    NotFoundError = chromadb.errors.NotFoundError


class PDFIngester:
    def __init__(self, collection_name: str = "rag_documents"):
        self.collection_name = collection_name
        self.client = get_chroma_client()
        self.api_key, self.base_url, self.api_version, self.deployment_name = load_config()
        
        try:
            self.collection = self.client.get_collection(collection_name)
            chunk_count = self.collection.count()
            print(f"Loaded existing collection with {chunk_count} chunks")
        except (ValueError, NotFoundError):
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "RAG document chunks"}
            )
            print("Created new collection")
    
    def is_database_populated(self) -> bool:
        try:
            chunk_count = self.collection.count()
            return chunk_count > 0
        except Exception:
            return False
    
    def get_existing_sources(self) -> set:
        try:
            results = self.collection.get(include=['metadatas'])
            sources = set()
            if results and 'metadatas' in results:
                for metadata in results['metadatas']:
                    if 'source' in metadata:
                        sources.add(metadata['source'])
            return sources
        except Exception:
            return set()
    
    def _clean_text(self, text: str) -> str:
        return clean_text(text)
    
    def _create_chunks(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
        return create_sliding_window_chunks(text, chunk_size, overlap)
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        try:
            print(f"Processing: {os.path.basename(pdf_path)}")
            
            doc = fitz.open(pdf_path)
            text = ""
            for page in doc:
                text += page.get_text() + "\n"
            doc.close()
            
            cleaned_text = self._clean_text(text)
            chunks = self._create_chunks(cleaned_text)
            
            if not chunks:
                return {"success": False, "error": "No text extracted from PDF"}
            
            print(f"  Created {len(chunks)} chunks")
            
            print("  Generating embeddings...")
            texts = [chunk['text'] for chunk in chunks]
            embeddings = embed_texts(texts)
            
            if not embeddings:
                return {"success": False, "error": "Failed to generate embeddings"}
            
            print("  Storing in database...")
            self.collection.add(
                ids=[chunk['id'] for chunk in chunks],
                documents=[chunk['text'] for chunk in chunks],
                embeddings=embeddings,
                metadatas=[{
                    'source': os.path.basename(pdf_path),
                    'chunk_id': chunk['id']
                } for chunk in chunks]
            )
            
            return {
                "success": True,
                "chunks": len(chunks),
                "file_size_mb": Path(pdf_path).stat().st_size / (1024 * 1024)
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def process_all_pdfs(self, data_dir: str = "../../data/raw", single_pdf: bool = False, force_reprocess: bool = False) -> Dict[str, Any]:
        pdf_files = list(Path(data_dir).glob("*.pdf"))
        
        if not pdf_files:
            return {"success": False, "error": "No PDF files found"}
        
        if single_pdf:
            pdf_files = pdf_files[:1]
            print("DEV MODE: Processing only 1 PDF for testing")
        
        print(f"Found {len(pdf_files)} PDF files")
        
        if not force_reprocess and self.is_database_populated():
            existing_sources = self.get_existing_sources()
            print(f"Database already contains data from {len(existing_sources)} sources")
            
            if existing_sources:
                print("Existing sources:")
                for source in sorted(existing_sources):
                    print(f"  - {source}")
            
            unprocessed_files = []
            for pdf_file in pdf_files:
                if pdf_file.name not in existing_sources:
                    unprocessed_files.append(pdf_file)
            
            if not unprocessed_files:
                print("\nAll PDF files have already been processed!")
                print("Use --force to reprocess all files.")
                return {
                    "success": True,
                    "total_pdfs": len(pdf_files),
                    "successful_pdfs": len(pdf_files),
                    "total_size_mb": 0,  # Already processed
                    "total_chunks": self.collection.count(),
                    "total_time": 0,
                    "meets_50mb": True,
                    "skipped": True
                }
            
            print(f"\nSkipping {len(pdf_files) - len(unprocessed_files)} already processed files")
            print(f"Processing {len(unprocessed_files)} new files")
            pdf_files = unprocessed_files
        
        total_chunks = 0
        total_size_mb = 0
        total_time = 0
        successful_files = 0
        
        for i, pdf_file in enumerate(pdf_files):
            print(f"\n{i+1}/{len(pdf_files)} Processing: {pdf_file.name}")
            print("-" * 50)
            
            start_time = time.time()
            result = self.process_pdf(str(pdf_file))
            process_time = time.time() - start_time
            total_time += process_time
            
            if result["success"]:
                total_chunks += result["chunks"]
                total_size_mb += result["file_size_mb"]
                successful_files += 1
                print(f"  SUCCESS: {result['chunks']} chunks in {process_time:.1f}s")
            else:
                print(f"  FAILED: {result['error']}")
        
        # Get total chunks including existing ones
        total_chunks_in_db = self.collection.count()
        
        print(f"\nIngestion Summary:")
        print(f"  Files processed: {successful_files}/{len(pdf_files)}")
        print(f"  Total size: {total_size_mb:.1f} MB")
        print(f"  New chunks added: {total_chunks}")
        print(f"  Total chunks in DB: {total_chunks_in_db}")
        print(f"  Processing time: {total_time:.1f}s")
        print(f"  Meets 50MB requirement: {'YES' if total_size_mb >= 50 else 'NO'}")
        
        return {
            "success": True,
            "total_pdfs": len(pdf_files),
            "successful_pdfs": successful_files,
            "total_size_mb": total_size_mb,
            "total_chunks": total_chunks,
            "total_chunks_in_db": total_chunks_in_db,
            "total_time": total_time,
            "meets_50mb": total_size_mb >= 50
        }


def main():
    """Main function for PDF ingestion."""
    import argparse
    
    parser = argparse.ArgumentParser(description="PDF Ingestion and Database Creation")
    parser.add_argument("--single-pdf", action="store_true", 
                       help="Process only one PDF for development/testing")
    parser.add_argument("--data-dir", default="../../data/raw",
                       help="Directory containing PDF files")
    parser.add_argument("--force", action="store_true",
                       help="Force reprocessing of all files, even if already processed")
    args = parser.parse_args()
    
    print("PDF INGESTION AND DATABASE CREATION")
    print("=" * 50)
    
    ingester = PDFIngester()
    result = ingester.process_all_pdfs(args.data_dir, args.single_pdf, args.force)
    
    if result["success"]:
        if result.get("skipped", False):
            print(f"\nAll files already processed! Database is up to date.")
        else:
            print(f"\nDatabase updated successfully!")
        print(f"Collection: {ingester.collection_name}")
        print(f"Total chunks in database: {result.get('total_chunks_in_db', result.get('total_chunks', 0))}")
    else:
        print(f"\nIngestion failed: {result['error']}")


if __name__ == "__main__":
    main()
