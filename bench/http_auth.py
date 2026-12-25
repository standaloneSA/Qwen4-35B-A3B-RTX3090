"""Optional bearer authentication for benchmark HTTP requests (stdlib only)."""
import os


def api_key():
    """Prefer the local vLLM key; fall back to the conventional OpenAI key."""
    return os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or None


def headers(initial=None, key=None):
    """Return a new headers dict; preserve explicit Authorization when supplied."""
    result = dict(initial or {})
    token = api_key() if key is None else key
    if token and not any(name.lower() == "authorization" for name in result):
        result["Authorization"] = f"Bearer {token}"
    return result
