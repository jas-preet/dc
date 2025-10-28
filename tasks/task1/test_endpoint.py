#!/usr/bin/env python3
"""
Simple test script to debug the Azure OpenAI endpoint
"""

import requests
import json
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

api_key = os.getenv('AZURE_OPENAI_API_KEY_41')
base_url = os.getenv('AZURE_OPENAI_ENDPOINT_41')
api_version = os.getenv('OPENAI_API_VERSION_41', '2024-12-01-preview')
deployment_name = os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME_41', 'gpt-4.1')

print(f"Testing Azure endpoint: {base_url}")
print(f"Deployment: {deployment_name}")
print(f"API Version: {api_version}")
print(f"API Key: {api_key[:10]}...")
print("-" * 50)

# Test 1: Check available models
print("1. Testing /v1/models endpoint...")
try:
    models_url = f"{base_url}openai/deployments?api-version={api_version}"
    headers = {'api-key': api_key}
    response = requests.get(models_url, headers=headers)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        models = response.json()
        print("Available deployments:")
        for model in models.get('data', []):
            print(f"  - {model.get('id', 'Unknown')}")
    else:
        print(f"Error: {response.text}")
except Exception as e:
    print(f"Exception: {e}")

print("-" * 50)

# Test 2: Try Azure OpenAI chat completion format
print("2. Testing Azure OpenAI chat completions...")

# Azure OpenAI format
endpoint = f"{base_url}openai/deployments/{deployment_name}/chat/completions?api-version={api_version}"

print(f"Testing endpoint: {endpoint}")

headers = {
    'api-key': api_key,
    'Content-Type': 'application/json'
}

# Azure format - no model in body, deployment name in URL
data = {
    'messages': [{'role': 'user', 'content': 'Hello, test message'}],
    'max_tokens': 10,
    'temperature': 0.7
}

try:
    response = requests.post(endpoint, headers=headers, json=data)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        print("SUCCESS!")
        result = response.json()
        print(f"Response: {result}")
        if 'choices' in result and len(result['choices']) > 0:
            print(f"Message: {result['choices'][0]['message']['content']}")
    else:
        print(f"Error: {response.text}")
except Exception as e:
    print(f"Exception: {e}")

print("-" * 50)

# Test 3: Try with streaming
print("3. Testing streaming...")
try:
    stream_data = {
        'messages': [{'role': 'user', 'content': 'Hello, test message'}],
        'max_tokens': 10,
        'temperature': 0.7,
        'stream': True
    }
    
    response = requests.post(endpoint, headers=headers, json=stream_data, stream=True)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        print("SUCCESS! Streaming response:")
        for line in response.iter_lines():
            if line:
                print(f"  {line.decode('utf-8')}")
    else:
        print(f"Error: {response.text}")
except Exception as e:
    print(f"Exception: {e}")

print("-" * 50)
print("Test completed!")
