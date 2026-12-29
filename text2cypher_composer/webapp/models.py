"""The models each configured provider makes available to the user's API key."""

from __future__ import annotations

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Tuple

import httpx

Groups = List[Dict[str, Any]]

# OpenAI lists every kind of model together, and doesn't say which ones can chat
_OPENAI_USABLE = re.compile(r"^(ft:)?(gpt-\d|o\d|chat-latest)")
_OPENAI_NOT_CHAT = re.compile(r"instruct|audio|realtime|transcribe|tts|image|search|codex|deep-research|-pro\b")


def _get(url: str, headers: Dict[str, str]) -> Dict[str, Any]:
    response = httpx.get(url, headers=headers, timeout=15)
    response.raise_for_status()
    return response.json()


def _openai(key: str) -> Groups:
    data = _get("https://api.openai.com/v1/models", {"Authorization": f"Bearer {key}"})["data"]
    # only the base model's name says what a fine-tuned one can do: the rest is chosen by its owner
    ids = sorted(
        m["id"] for m in data
        if _OPENAI_USABLE.match(m["id"]) and not _OPENAI_NOT_CHAT.search(m["id"].replace("ft:", "").split(":")[0])
    )
    tuned = [i for i in ids if i.startswith("ft:")]
    return [
        {"label": "OpenAI", "models": [i for i in ids if i not in tuned]},
        {"label": "OpenAI, fine-tuned", "models": [i for i in tuned if ":ckpt-step-" not in i]},
        {"label": "OpenAI, fine-tuning checkpoints", "models": [i for i in tuned if ":ckpt-step-" in i]},
    ]


def _anthropic(key: str) -> Groups:
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    data = _get("https://api.anthropic.com/v1/models?limit=1000", headers)["data"]
    return [{"label": "Anthropic", "models": [m["id"] for m in data]}]


def _google(key: str) -> Groups:
    url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"
    models = _get(url, {"x-goog-api-key": key})["models"]
    names = [m["name"].split("/")[-1] for m in models if "generateContent" in m.get("supportedGenerationMethods", [])]
    return [{"label": "Google", "models": sorted(n for n in names if n.startswith("gemini"))}]


def _deepseek(key: str) -> Groups:
    data = _get("https://api.deepseek.com/models", {"Authorization": f"Bearer {key}"})["data"]
    return [{"label": "DeepSeek", "models": sorted(m["id"] for m in data)}]


PROVIDERS: Dict[str, Tuple[str, Callable[[str], Groups]]] = {
    "OPENAI_API_KEY": ("OpenAI", _openai),
    "ANTHROPIC_API_KEY": ("Anthropic", _anthropic),
    "GOOGLE_API_KEY": ("Google", _google),
    "DEEPSEEK_API_KEY": ("DeepSeek", _deepseek),
}

_cache: Dict[str, Groups] = {}
_lock = threading.Lock()


def list_models() -> Dict[str, Any]:
    """Every configured provider's models, asked once per session; failures are asked again."""

    def fetch(name: str) -> Tuple[Groups, List[str]]:
        label, ask = PROVIDERS[name]
        if name not in _cache:
            try:
                _cache[name] = [g for g in ask(os.environ[name]) if g["models"]]
            except httpx.HTTPStatusError as e:
                reason = "the API key was refused" if e.response.status_code in (401, 403) else f"error {e.response.status_code}"
                return [], [f"Can't list {label}'s models: {reason}."]
            except Exception as e:  # offline, or an unexpected answer
                return [], [f"Can't list {label}'s models ({type(e).__name__})."]
        return _cache[name], []

    names = [n for n in PROVIDERS if os.environ.get(n)]
    with _lock, ThreadPoolExecutor(len(PROVIDERS)) as pool:
        results = list(pool.map(fetch, names))
    return {"groups": [g for groups, _ in results for g in groups], "errors": [e for _, errors in results for e in errors]}
