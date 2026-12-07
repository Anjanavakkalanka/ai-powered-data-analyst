
import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("NVIDIA_API_KEY")

if not api_key:
    print("API key not found. Check your .env file.")
    raise SystemExit

url = "https://integrate.api.nvidia.com/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

payload = {
    "model": "nvidia/nemotron-3.5-bolt-e4b",
    "messages": [
        {
            "role": "user",
            "content": "Hello! Introduce yourself in one sentence."
        }
    ],
    "max_tokens": 100
}

try:
    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    print("NVIDIA AI Response:")
    print(result["choices"][0]["message"]["content"])

except requests.exceptions.RequestException as error:
    print("API connection error:", error)
