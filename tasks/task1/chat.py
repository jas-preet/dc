#!/usr/bin/env python3

import os
import sys
import time
import uuid
import requests
import json

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'common'))

from db_utils import get_chroma_client, load_config
from chat_utils import make_chat_api_call, print_chat_stats
from embedding_utils import calculate_cost

MAX_MESSAGES = 10
CHROMA_COLLECTION_NAME = "chat_memory"


def init_chroma():
    try:
        import chromadb
        NotFoundError = chromadb.errors.NotFoundError
    except:
        NotFoundError = ValueError
    
    client = get_chroma_client()
    try:
        collection = client.get_collection(CHROMA_COLLECTION_NAME)
    except (ValueError, NotFoundError):
        collection = client.create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"description": "Chat conversation history"}
        )
    return collection


def load_conversation_history(collection):
    try:
        results = collection.get()
        if not results["ids"]:
            return []
        
        messages = []
        for i, message_id in enumerate(results["ids"]):
            messages.append({
                "role": results["metadatas"][i]["role"],
                "content": results["documents"][i],
                "timestamp": results["metadatas"][i]["timestamp"]
            })
        
        messages.sort(key=lambda x: x["timestamp"])
        return messages[-MAX_MESSAGES:]
    except Exception as e:
        print(f"Warning: Could not load conversation history: {e}")
        return []


def save_message(collection, role, content):
    try:
        message_id = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        timestamp = time.time()
        
        collection.add(
            documents=[content],
            metadatas=[{"role": role, "timestamp": timestamp}],
            ids=[message_id]
        )
        
        all_results = collection.get()
        if len(all_results["ids"]) > MAX_MESSAGES:
            messages_with_timestamps = []
            for i, message_id in enumerate(all_results["ids"]):
                messages_with_timestamps.append({
                    "id": message_id,
                    "timestamp": all_results["metadatas"][i]["timestamp"]
                })
            
            messages_with_timestamps.sort(key=lambda x: x["timestamp"])
            messages_to_delete = messages_with_timestamps[:-MAX_MESSAGES]
            if messages_to_delete:
                collection.delete(ids=[msg["id"] for msg in messages_to_delete])
    except Exception as e:
        print(f"Warning: Could not save message: {e}")


def stream_chat_response(api_key, base_url, deployment_name, api_version, messages):
    return make_chat_api_call(
        api_key, base_url, deployment_name, api_version, 
        messages, max_tokens=1000, temperature=0.7, stream=True
    )


def print_stats(prompt_tokens, completion_tokens, cost, latency_ms):
    print_chat_stats(prompt_tokens, completion_tokens, cost, latency_ms)


def main():
    print("Chat started. Type 'exit' to quit.\n")
    
    try:
        api_key, base_url, api_version, deployment_name = load_config()
        collection = init_chroma()
        conversation_history = load_conversation_history(collection)
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['exit', 'quit', 'bye']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            save_message(collection, "user", user_input)
            
            messages = [{"role": msg["role"], "content": msg["content"]} 
                       for msg in conversation_history]
            messages.append({"role": "user", "content": user_input})
            
            print("Assistant: ", end="", flush=True)
            response_text, prompt_tokens, completion_tokens, latency_ms = stream_chat_response(
                api_key, base_url, deployment_name, api_version, messages
            )
            
            if response_text:
                save_message(collection, "assistant", response_text)
                conversation_history.append({"role": "user", "content": user_input})
                conversation_history.append({"role": "assistant", "content": response_text})
                
                if len(conversation_history) > MAX_MESSAGES:
                    conversation_history = conversation_history[-MAX_MESSAGES:]
                
                cost = calculate_cost(prompt_tokens, completion_tokens)
                print_stats(prompt_tokens, completion_tokens, cost, latency_ms)
            else:
                print("Failed to get response from assistant.")
    
    except KeyboardInterrupt:
        print("\n\nChat interrupted!")
    except Exception as e:
        print(f"\nError: {e}")
        print("Please check your .env file and ensure your OpenAI API key is valid.")


if __name__ == "__main__":
    main()
