#!/usr/bin/env python3

import time
from typing import List, Tuple

COST_PER_1K_TOKENS = 0.00015


def embed_texts(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    if not texts:
        return []
    
    import requests
    import json
    import random
    from db_utils import load_config
    
    api_key, base_url, api_version, deployment_name = load_config()
    
    embeddings = []
    batch_size = 1  # Process one text at a time to minimize rate limiting
    max_retries = 5
    base_delay = 5.0  # Start with 5 second delay
    
    print(f"Generating embeddings for {len(texts)} texts with rate limiting protection...")
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        success = False
        retry_count = 0
        
        while not success and retry_count < max_retries:
            try:
                url = f"{base_url}openai/deployments/text-embedding-ada-002/embeddings?api-version={api_version}"
                
                headers = {
                    'api-key': api_key,
                    'Content-Type': 'application/json'
                }
                
                data = {
                    'model': model,
                    'input': batch_texts
                }
                
                response = requests.post(url, headers=headers, json=data)
                
                if response.status_code == 200:
                    result = response.json()
                    batch_embeddings = [item['embedding'] for item in result['data']]
                    embeddings.extend(batch_embeddings)
                    success = True
                    print(f"✓ Processed batch {i//batch_size + 1}/{len(texts)//batch_size + 1}")
                    
                elif response.status_code == 429:
                    retry_count += 1
                    delay = base_delay * (2 ** retry_count) + random.uniform(0, 1)
                    print(f"Rate limited (attempt {retry_count}/{max_retries}), waiting {delay:.1f}s...")
                    time.sleep(delay)
                    
                else:
                    print(f"Error generating embeddings: {response.status_code} - {response.text}")
                    embeddings.extend([[0.0] * 1536 for _ in batch_texts])
                    success = True
                    
            except Exception as e:
                retry_count += 1
                if retry_count < max_retries:
                    delay = base_delay * (2 ** retry_count) + random.uniform(0, 1)
                    print(f"Exception (attempt {retry_count}/{max_retries}): {e}, waiting {delay:.1f}s...")
                    time.sleep(delay)
                else:
                    print(f"Max retries exceeded for batch {i//batch_size + 1}: {e}")
                    embeddings.extend([[0.0] * 1536 for _ in batch_texts])
                    success = True
        
        if not success:
            print(f"Failed to process batch {i//batch_size + 1} after {max_retries} retries")
            embeddings.extend([[0.0] * 1536 for _ in batch_texts])
        
        if i + batch_size < len(texts):
            delay = base_delay + random.uniform(0, 2)
            time.sleep(delay)
    
    print(f"Completed embedding generation: {len(embeddings)} embeddings created")
    return embeddings


def calculate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    total_tokens = prompt_tokens + completion_tokens
    return (total_tokens / 1000) * COST_PER_1K_TOKENS
