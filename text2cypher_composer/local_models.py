"""Local Hugging Face models, base or instruct, as a `Runnable` for `run(model=...)`.

Local causal LMs expect the question in one of two formats:

- "plain": plain text to continue. Base models, e.g. `meta-llama/Llama-3.1-8B`.
  They tend to keep writing after the query, so only the first query is kept.
- "chat": the model's own chat template. Chat/instruct models, e.g. Domyn Edge,
  Llama Instruct, Qwen Instruct. Their `<think>...</think>` block, if any, is removed.

`load_local_model` picks the format from the tokenizer: "chat" if it has a chat
template, "plain" otherwise (see `detect_prompt_format`). Model names are not
used, since Llama base and Llama Instruct differ by one word but need different
formats. No test question is sent to the model: the template is part of the
tokenizer's files.

A template doesn't prove that a model was trained to chat: some base models ship
one too (e.g. `Qwen/Qwen2.5-7B`). Pass `prompt_format="plain"` for those.

Needs the optional fine-tuning dependencies, imported lazily:
`pip install "text2cypher-composer[finetune]"`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from langchain_core.messages import BaseMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable

from .finetuning import mps_supports_bf16

PROMPT_FORMATS = ("auto", "chat", "plain")

_ROLES = {"human": "user", "ai": "assistant", "system": "system"}

# Text a base model appends after the query when it does not stop.
_TAIL = re.compile(
    r"^\s*(?:question|answer|explanation|note|examples?|cypher query|neo4j output|output|"
    r"\[query natural language\]|\[query cypher\]|\[output neo4j\])\s*:?",
    re.IGNORECASE,
)
_LITERAL = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|(?<!`)`[^`\n]+`(?!`)")


def detect_prompt_format(tokenizer: Any) -> str:
    """"chat" if `tokenizer` has a chat template, "plain" otherwise. Doesn't run the model."""
    return "chat" if getattr(tokenizer, "chat_template", None) else "plain"


def _resolve_prompt_format(tokenizer: Any, prompt_format: str) -> str:
    if prompt_format not in PROMPT_FORMATS:
        raise ValueError(f"`prompt_format` must be one of {PROMPT_FORMATS}, got {prompt_format!r}.")
    detected = detect_prompt_format(tokenizer)
    if prompt_format == "auto":
        return detected
    if prompt_format == "chat" and detected == "plain":
        raise ValueError("prompt_format='chat' needs a tokenizer with a chat template, and this one has none.")
    return prompt_format


def _to_messages(value: Any) -> List[Dict[str, str]]:
    if isinstance(value, PromptValue):
        value = value.to_messages()
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    return [{"role": _ROLES[m.type], "content": m.content} if isinstance(m, BaseMessage) else m for m in value]


def _render_plain(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    return (tokenizer.bos_token or "") + "\n\n".join(m["content"] for m in messages) + "\n"


def _render_chat(tokenizer: Any, messages: List[Dict[str, str]], thinking: bool) -> str:
    from jinja2.exceptions import TemplateError

    def render(msgs):
        # Templates without a thinking mode ignore `enable_thinking`.
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )

    try:
        return render(messages)
    except TemplateError:
        # Some templates (e.g. Gemma 2) reject the system role: move its text into the user turn.
        if len(messages) < 2 or messages[0]["role"] != "system" or messages[1]["role"] != "user":
            raise
        merged = {"role": "user", "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}
        return render([merged, *messages[2:]])


def _strip_thinking(text: str) -> str:
    """Keep only what follows `</think>`. Reasoning cut off by the token limit means no answer."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return "" if "<think>" in text else text


def _strip_special_tokens(tokenizer: Any, text: str) -> str:
    special = set(tokenizer.all_special_tokens)
    special.update(t.content for t in getattr(tokenizer, "added_tokens_decoder", {}).values() if t.special)
    for token in special:
        text = text.replace(token, "")
    return text.strip()


def _first_query(text: str) -> str:
    """Keep the first query and drop whatever the model adds after it. No extra text, no change."""
    text = re.sub(r"^```(?:cypher)?\s*", "", text.strip(), flags=re.IGNORECASE)
    # String literals are masked (same length) so the cut never falls inside a value.
    masked = _LITERAL.sub(lambda m: "x" * len(m.group()), text)
    ends = [i for i in (masked.find(";"), masked.find("```")) if i >= 0]
    pos, seen_return = 0, False
    for line in masked.splitlines(keepends=True):
        blank_after_query = (
            seen_return and not line.strip() and not re.match(r"\s*union\b", masked[pos:], re.IGNORECASE)
        )
        if pos and (_TAIL.match(line) or blank_after_query):
            ends.append(pos)
            break
        seen_return = seen_return or bool(re.search(r"\breturn\b", line, re.IGNORECASE))
        pos += len(line)
    return text[: min(ends)].strip() if ends else text


def _stop_after_query(tokenizer: Any, prompt_len: int):
    """Stop once the first query is complete and the model is already writing something else."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopAfterQuery(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            text = tokenizer.decode(input_ids[0, prompt_len:], skip_special_tokens=True)
            # Only complete lines: a half-written string or UNION must not stop it.
            lines = text[: text.rfind("\n") + 1].strip()
            done = bool(lines) and not lines.startswith("```") and _first_query(lines) != lines
            return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([StopAfterQuery()])


class LocalModel(Runnable):
    """An already loaded `transformers` causal LM and its tokenizer, ready for `run(model=...)`.

    Use it directly when you load the model yourself (e.g. quantized), otherwise see
    `load_local_model`. `prompt_format` holds the format in use, "chat" or "plain".
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        prompt_format: str = "auto",
        thinking: bool = False,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 0,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.prompt_format = _resolve_prompt_format(tokenizer, prompt_format)
        self.thinking = thinking
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.seed = seed

    def render_prompt(self, value: Any) -> str:
        """The exact text sent to the model for `value` (a prompt, a list of messages, or a string)."""
        messages = _to_messages(value)
        if self.prompt_format == "chat":
            return _render_chat(self.tokenizer, messages, self.thinking)
        return _render_plain(self.tokenizer, messages)

    def _eos_ids(self) -> List[int]:
        # Chat models often end a turn with a token other than the tokenizer's EOS.
        eos = self.model.generation_config.eos_token_id
        ids = [] if eos is None else list(eos) if isinstance(eos, (list, tuple)) else [eos]
        if self.tokenizer.eos_token_id is not None and self.tokenizer.eos_token_id not in ids:
            ids.append(self.tokenizer.eos_token_id)
        return ids

    def invoke(self, input: Any, config: Optional[Any] = None, **kwargs: Any) -> str:
        return self._call_with_config(self._generate, input, config)

    def _generate(self, value: Any) -> str:
        import torch

        prompt = self.render_prompt(value)
        # The rendered text already contains the special tokens, BOS included.
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        prompt_len = enc["input_ids"].shape[1]

        if self.temperature == 0:
            options = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        else:
            # Same seed for every question: a result doesn't depend on the order of the questions.
            torch.manual_seed(self.seed)
            options = {"do_sample": True, "temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k}
        eos = self._eos_ids()
        if eos:
            pad = self.tokenizer.pad_token_id
            options.update(eos_token_id=eos, pad_token_id=eos[0] if pad is None else pad)
        if self.prompt_format == "plain":
            options["stopping_criteria"] = _stop_after_query(self.tokenizer, prompt_len)

        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, **options)
        raw = self.tokenizer.decode(out[0, prompt_len:], skip_special_tokens=False)

        if self.prompt_format == "plain":
            return _first_query(_strip_special_tokens(self.tokenizer, raw))
        # Some templates already open <think> in the prompt, so the answer only has the closing tag.
        if prompt.rstrip().endswith("<think>"):
            raw = "<think>" + raw
        return _strip_special_tokens(self.tokenizer, _strip_thinking(raw))


def load_local_model(
    model_id: str,
    adapter_path: Optional[Union[str, Path]] = None,
    prompt_format: str = "auto",
    trust_remote_code: bool = False,
    revision: Optional[str] = None,
    device: Optional[str] = None,
    **generation_options: Any,
) -> LocalModel:
    """Load a local Hugging Face model as a `Runnable`, detecting the prompt format it needs.

    Args:
        model_id: Hugging Face repo id or local folder.
        adapter_path: optional LoRA adapter. It must have been trained with the same prompt
            format. For adapters made by `finetune_lora` use `load_finetuned_model`, which
            keeps the prompt they are normally used with.
        prompt_format: "auto" (detect it from the tokenizer), "chat" or "plain".
        trust_remote_code: allow running Python code downloaded from the model's repo. Some
            models, Domyn Edge included, can't be loaded without it. It is never turned on
            automatically: read the code first, and pin the version you read with `revision`.
        revision: branch, tag or commit of `model_id`.
        device: e.g. "cuda", "mps", "cpu". Default: the first available, in this order.
        generation_options: `LocalModel` options: `thinking`, `max_new_tokens`, `temperature`,
            `top_p`, `top_k`, `seed`.

    The model is loaded in BF16, without quantization.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "load_local_model requires the optional fine-tuning dependencies "
            '(torch, transformers). Install them with `pip install "text2cypher-composer[finetune]"`.'
        ) from e

    source = {"revision": revision, "trust_remote_code": trust_remote_code}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **source)
    _resolve_prompt_format(tokenizer, prompt_format)  # fail before loading the weights

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "mps" if torch.backends.mps.is_available() and mps_supports_bf16(torch) else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **source).to(device)
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return LocalModel(model, tokenizer, prompt_format=prompt_format, **generation_options)
