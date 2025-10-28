#!/usr/bin/env python3

import time
import json
import requests
from typing import List, Dict, Any, Tuple


def make_chat_api_call(
    api_key: str, 
    base_url: str, 
    deployment_name: str, 
    api_version: str,
    messages: List[Dict[str, str]], 
    max_tokens: int = 1000,
    temperature: float = 0.7,
    stream: bool = False
) -> Tuple[str, int, int, float]:
    start_time = time.time()
    response_text = ""
    prompt_tokens = 0
    completion_tokens = 0
    
    try:
        url = f"{base_url}openai/deployments/{deployment_name}/chat/completions?api-version={api_version}"
        
        headers = {
            'api-key': api_key,
            'Content-Type': 'application/json'
        }
        
        data = {
            'messages': messages,
            'max_tokens': max_tokens,
            'temperature': temperature,
            'stream': stream
        }
        
        if stream:
            return _handle_streaming_response(url, headers, data, messages, start_time)
        else:
            return _handle_regular_response(url, headers, data, messages, start_time)
            
    except Exception as e:
        print(f"Error during API call: {e}")
        return "", 0, 0, (time.time() - start_time) * 1000


def _handle_streaming_response(url: str, headers: Dict, data: Dict, messages: List[Dict], start_time: float) -> Tuple[str, int, int, float]:
    response_text = ""
    
    try:
        response = requests.post(url, headers=headers, json=data, stream=True)
        
        if response.status_code != 200:
            raise Exception(f"API call failed with status {response.status_code}: {response.text}")
        
        for line in response.iter_lines():
            if line:
                line_str = line.decode('utf-8')
                if line_str.startswith('data: '):
                    data_str = line_str[6:]
                    if data_str.strip() == '[DONE]':
                        break
                    
                    try:
                        chunk = json.loads(data_str)
                        if 'choices' in chunk and len(chunk['choices']) > 0:
                            choice = chunk['choices'][0]
                            if 'delta' in choice and 'content' in choice['delta']:
                                content = choice['delta']['content']
                                response_text += content
                                print(content, end="", flush=True)
                    except json.JSONDecodeError:
                        continue
        
        print()
        
    except Exception as e:
        print(f"\nError during streaming: {e}")
        return "", 0, 0, (time.time() - start_time) * 1000
    
    prompt_tokens = sum(len(msg['content'].split()) for msg in messages) * 1.3
    completion_tokens = len(response_text.split()) * 1.3
    
    latency_ms = (time.time() - start_time) * 1000
    return response_text, int(prompt_tokens), int(completion_tokens), latency_ms


def _handle_regular_response(url: str, headers: Dict, data: Dict, messages: List[Dict], start_time: float) -> Tuple[str, int, int, float]:
    try:
        response = requests.post(url, headers=headers, json=data)
        
        if response.status_code == 200:
            result = response.json()
            response_text = result['choices'][0]['message']['content'].strip()
            
            # Estimate tokens
            prompt_tokens = sum(len(msg['content'].split()) for msg in messages) * 1.3
            completion_tokens = len(response_text.split()) * 1.3
            
            latency_ms = (time.time() - start_time) * 1000
            return response_text, int(prompt_tokens), int(completion_tokens), latency_ms
        else:
            raise Exception(f"API call failed: {response.status_code} - {response.text}")
            
    except Exception as e:
        print(f"Error during API call: {e}")
        return "", 0, 0, (time.time() - start_time) * 1000


def print_chat_stats(prompt_tokens: int, completion_tokens: int, cost: float, latency_ms: float):
    print(f"[stats] prompt={prompt_tokens} completion={completion_tokens} cost=${cost:.5f} latency={latency_ms:.0f} ms")


def create_rag_prompt(query: str, context: str, max_tokens: int = 500) -> str:
    return f"""Answer this question using the context below. Use [1], [2], etc. to cite specific chunks.
If information is from multiple chunks, cite all relevant ones.
If you're unsure, say so.
Keep answer under {max_tokens} tokens.

Context: {context}

Question: {query}

Answer:"""


def extract_citations_from_answer(answer: str) -> List[int]:
    import re
    citation_numbers = sorted(list(set(map(int, re.findall(r'\[(\d+)\]', answer)))))
    return citation_numbers


def format_citations(citations: List[str]) -> str:
    if not citations:
        return "No sources"
    return ", ".join(citations)

