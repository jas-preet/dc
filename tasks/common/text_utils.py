#!/usr/bin/env python3

import re
from typing import List, Dict, Any


def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def create_sliding_window_chunks(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
    if not text.strip():
        return []
    
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    chunk_id = 0
    
    for para in paragraphs:
        if len(para) <= chunk_size:
            chunks.append({
                'id': f"chunk_{chunk_id}",
                'text': para
            })
            chunk_id += 1
        else:
            words = para.split()
            for i in range(0, len(words), chunk_size - overlap):
                chunk_words = words[i:i + chunk_size]
                chunk_text = ' '.join(chunk_words)
                chunks.append({
                    'id': f"chunk_{chunk_id}",
                    'text': chunk_text
                })
                chunk_id += 1
    
    return chunks


def create_paragraph_chunks(text: str, max_chunk_size: int = 1000) -> List[Dict[str, Any]]:
    if not text.strip():
        return []
    
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    chunk_id = 0
    
    for para in paragraphs:
        if len(para) <= max_chunk_size:
            chunks.append({
                'id': f"chunk_{chunk_id}",
                'text': para
            })
            chunk_id += 1
        else:
            sentences = re.split(r'(?<=[.!?])\s+', para)
            current_chunk = ""
            
            for sentence in sentences:
                if len(current_chunk + " " + sentence) <= max_chunk_size:
                    current_chunk += (" " + sentence if current_chunk else sentence)
                else:
                    if current_chunk:
                        chunks.append({
                            'id': f"chunk_{chunk_id}",
                            'text': current_chunk.strip()
                        })
                        chunk_id += 1
                    current_chunk = sentence
            
            if current_chunk:
                chunks.append({
                    'id': f"chunk_{chunk_id}",
                    'text': current_chunk.strip()
                })
                chunk_id += 1
    
    return chunks


def calculate_text_metrics(text: str) -> Dict[str, Any]:
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return {
        'char_count': len(text),
        'word_count': len(words),
        'sentence_count': len(sentences),
        'avg_words_per_sentence': len(words) / len(sentences) if sentences else 0,
        'avg_chars_per_word': len(text) / len(words) if words else 0
    }


def extract_keywords(text: str, max_keywords: int = 10) -> List[str]:
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
        'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these',
        'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'
    }
    
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    
    word_counts = {}
    for word in words:
        if len(word) > 2 and word not in stop_words:
            word_counts[word] = word_counts.get(word, 0) + 1
    
    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    return [word for word, count in sorted_words[:max_keywords]]


def create_context_with_citations(chunks: List[Dict[str, Any]]) -> str:
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(f"[{i+1}] {chunk['text']}")
    return "\n\n".join(context_parts)

