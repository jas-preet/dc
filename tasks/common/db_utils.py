#!/usr/bin/env python3

import os
import sys
from typing import Tuple, Any
from dotenv import load_dotenv
import chromadb
from chromadb.config import Settings

os.environ['CHROMA_TELEMETRY'] = 'false'

class TelemetryFilter:
    def __init__(self, original_stderr):
        self.original_stderr = original_stderr
    
    def write(self, text):
        if 'Failed to send telemetry event' not in text:
            self.original_stderr.write(text)
    
    def flush(self):
        self.original_stderr.flush()

sys.stderr = TelemetryFilter(sys.stderr)

def load_config() -> Tuple[str, str, str, str]:
    load_dotenv()
    
    api_key = os.getenv("AZURE_OPENAI_API_KEY_41")
    if not api_key:
        raise ValueError("Azure OpenAI API key not found. Please set AZURE_OPENAI_API_KEY_41 in your .env file.")
    
    base_url = os.getenv("AZURE_OPENAI_ENDPOINT_41")
    api_version = os.getenv("OPENAI_API_VERSION_41", "2024-12-01-preview")
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_41", "gpt-4.1")
    
    return api_key, base_url, api_version, deployment_name


def get_chroma_client(persist_directory: str = "./data/vecdb/chroma_db") -> chromadb.Client:
    return chromadb.Client(
        Settings(
            persist_directory=persist_directory,
            anonymized_telemetry=False
        )
    )
