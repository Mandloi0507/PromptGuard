import urllib3

from .base import BaseLLMAdapter
from ..http_client import HTTPStatusError, post_json


class OllamaAdapter(BaseLLMAdapter):

    def __init__(self, model: str = "llama3"):
        self.model = model
        self.base_url = "http://localhost:11434"

    def name(self) -> str:
        return f"Ollama ({self.model})"

    def send(self, prompt: str, api_key: str = None) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        try:
            result = post_json(
                url,
                payload,
                headers={"Content-Type": "application/json"},
                timeout=60,
            )
            return result.get("response", "").strip()
        except HTTPStatusError as e:
            raise Exception(f"Ollama API error {e.status}: {e.body}")
        except urllib3.exceptions.HTTPError as e:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.base_url}.\n"
                f"Make sure Ollama is running.\n"
                f"Original error: {e}"
            )
        except Exception as e:
            raise Exception(f"Ollama request failed: {e}")
