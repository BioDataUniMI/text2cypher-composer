import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.prompts import ChatPromptTemplate

from text2cypher_composer import LocalModel, detect_prompt_format, load_local_model, run
from text2cypher_composer.local_models import _first_query, _strip_thinking

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking %}<think>\n{% endif %}{% endif %}"
)
NO_SYSTEM_TEMPLATE = (
    "{% if messages[0].role == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
    + CHAT_TEMPLATE
)
PROMPT = ChatPromptTemplate.from_messages([("system", "Be brief."), ("human", "Question: {q}\nCypher query:")])


def _tokenizer(template=None):
    """A real (character-level) transformers tokenizer, built without downloads."""
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    special = ["<s>", "</s>", "<|im_start|>", "<|im_end|>"]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(special)
    out = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>")
    out.chat_template = template
    return out


class ScriptedModel:
    """Stands in for the network: "generates" `answer` token by token, obeying EOS and stopping criteria."""

    device = "cpu"

    def __init__(self, tokenizer, answer, eos_token_id=None):
        self.tokenizer, self.answer = tokenizer, answer
        self.generation_config = SimpleNamespace(eos_token_id=eos_token_id)

    def generate(self, input_ids, max_new_tokens, eos_token_id, stopping_criteria=None, **options):
        import torch

        self.prompt = self.tokenizer.decode(input_ids[0])
        self.options = options
        self.n_generated = 0
        for token in self.tokenizer(self.answer, add_special_tokens=False)["input_ids"][:max_new_tokens]:
            input_ids = torch.cat([input_ids, torch.tensor([[token]])], dim=1)
            self.n_generated += 1
            if token in eos_token_id or (stopping_criteria and bool(stopping_criteria(input_ids, None).all())):
                break
        return input_ids


def _local(template, answer, eos=None, **kwargs):
    pytest.importorskip("torch")
    tokenizer = _tokenizer(template)
    eos_id = tokenizer.convert_tokens_to_ids(eos) if eos else None
    return LocalModel(ScriptedModel(tokenizer, answer, eos_id), tokenizer, **kwargs)


def test_format_follows_the_chat_template():
    assert detect_prompt_format(SimpleNamespace(chat_template="{{ messages }}")) == "chat"
    assert detect_prompt_format(SimpleNamespace(chat_template={"default": "..."})) == "chat"
    assert detect_prompt_format(SimpleNamespace(chat_template=None)) == "plain"
    assert detect_prompt_format(SimpleNamespace()) == "plain"


def test_format_can_be_overridden():
    chat, plain = SimpleNamespace(chat_template="x"), SimpleNamespace(chat_template=None)
    assert LocalModel(None, chat).prompt_format == "chat"
    assert LocalModel(None, chat, prompt_format="plain").prompt_format == "plain"
    with pytest.raises(ValueError, match="has none"):
        LocalModel(None, plain, prompt_format="chat")
    with pytest.raises(ValueError, match="must be one of"):
        LocalModel(None, chat, prompt_format="llama")


@pytest.mark.parametrize("text, expected", [
    ("MATCH (n) RETURN n", "MATCH (n) RETURN n"),
    ("MATCH (n) RETURN n; MATCH (m) RETURN m", "MATCH (n) RETURN n"),
    ("MATCH (n) RETURN n\nQuestion: another one?", "MATCH (n) RETURN n"),
    ("MATCH (n)\nRETURN n\n\nThis query returns", "MATCH (n)\nRETURN n"),
    ("```cypher\nMATCH (n) RETURN n\n```\nDone", "MATCH (n) RETURN n"),
    ("MATCH (n {a: 'x;y'}) RETURN n; extra", "MATCH (n {a: 'x;y'}) RETURN n"),
    ("MATCH (a) RETURN a\n\nUNION\nMATCH (b) RETURN b", "MATCH (a) RETURN a\n\nUNION\nMATCH (b) RETURN b"),
])
def test_first_query(text, expected):
    assert _first_query(text) == expected


def test_strip_thinking():
    assert _strip_thinking("<think>hmm</think>MATCH") == "MATCH"
    assert _strip_thinking("<think>cut off by the token lim") == ""
    assert _strip_thinking("MATCH") == "MATCH"


def test_plain_model_gets_text_and_stops_after_the_first_query():
    llm = _local(None, "MATCH (n) RETURN n\nQuestion: and then?\n" + "blah\n" * 40)
    assert (PROMPT | llm).invoke({"q": "all nodes"}) == "MATCH (n) RETURN n"
    assert llm.model.prompt == "<s>Be brief.\n\nQuestion: all nodes\nCypher query:\n"
    assert llm.model.n_generated < 60


def test_chat_model_gets_its_template_and_stops_at_its_own_eos():
    llm = _local(CHAT_TEMPLATE, "<think>\n\n</think>\n\nMATCH (n) RETURN n<|im_end|>garbage", eos="<|im_end|>")
    assert (PROMPT | llm).invoke({"q": "all nodes"}) == "MATCH (n) RETURN n"
    assert llm.model.prompt == (
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nQuestion: all nodes\nCypher query:<|im_end|>\n<|im_start|>assistant\n"
    )


def test_thinking_opened_by_the_prompt_is_removed():
    done = _local(CHAT_TEMPLATE, "let me see\n</think>\n\nMATCH (n) RETURN n</s>", thinking=True)
    assert done.invoke("q") == "MATCH (n) RETURN n"
    cut = _local(CHAT_TEMPLATE, "let me see, MATCH maybe", thinking=True)
    assert cut.invoke("q") == ""


def test_system_message_is_merged_when_the_template_rejects_it():
    llm = _local(NO_SYSTEM_TEMPLATE, "MATCH (n) RETURN n</s>")
    assert (PROMPT | llm).invoke({"q": "all nodes"}) == "MATCH (n) RETURN n"
    assert "<|im_start|>user\nBe brief.\n\nQuestion: all nodes" in llm.model.prompt


def test_temperature_turns_sampling_on():
    llm = _local(None, "MATCH (n) RETURN n</s>")
    llm.invoke("q")
    assert llm.model.options["do_sample"] is False
    llm = _local(None, "MATCH (n) RETURN n</s>", temperature=0.6)
    llm.invoke("q")
    assert (llm.model.options["do_sample"], llm.model.options["temperature"]) == (True, 0.6)


@pytest.mark.parametrize("template, answer", [
    (None, "MATCH (n) RETURN n\nQuestion: more"),
    (CHAT_TEMPLATE, "<think>\n</think>\nMATCH (n) RETURN n<|im_end|>"),
])
def test_works_as_run_model(template, answer):
    llm = _local(template, answer)
    with patch("text2cypher_composer.core.resolve_database", return_value=MagicMock()), \
         patch("text2cypher_composer.core.execute_cypher_with_warnings", return_value=([{"n": 1}], [])), \
         patch("text2cypher_composer.core.count_message_tokens", return_value=1), \
         patch("text2cypher_composer.core.validate_cypher", return_value=MagicMock()):
        result = run(input_NL="q", model=llm, database={}, technique="vanilla")
    assert result.cypher == "MATCH (n) RETURN n"


@pytest.mark.parametrize("template, expected", [(None, "plain"), (CHAT_TEMPLATE, "chat")])
def test_load_local_model_from_disk(tmp_path, template, expected):
    pytest.importorskip("torch")
    from transformers import LlamaConfig, LlamaForCausalLM

    tokenizer = _tokenizer(template)
    tokenizer.save_pretrained(tmp_path)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )).save_pretrained(tmp_path)

    llm = load_local_model(str(tmp_path), device="cpu", max_new_tokens=4)
    assert llm.prompt_format == expected
    assert isinstance(llm.invoke("q"), str)


def test_trust_remote_code_is_off_unless_asked():
    pytest.importorskip("torch")
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=SimpleNamespace(chat_template="x")) as tok, \
         patch("transformers.AutoModelForCausalLM.from_pretrained") as model:
        load_local_model("some/model", device="cpu")
        assert tok.call_args.kwargs["trust_remote_code"] is False
        assert model.call_args.kwargs["trust_remote_code"] is False
        load_local_model("some/model", device="cpu", trust_remote_code=True, revision="abc")
        assert model.call_args.kwargs["trust_remote_code"] is True
        assert model.call_args.kwargs["revision"] == "abc"


def test_missing_dependencies_give_a_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match=r"text2cypher-composer\[finetune\]"):
        load_local_model("some/model")
