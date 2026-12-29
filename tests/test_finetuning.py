"""The training libraries are replaced by mocks: nothing is downloaded, trained or run."""
import sys
from unittest.mock import MagicMock

import pandas as pd
import pytest

from text2cypher_composer import LoRATrainingConfig, finetune_lora, load_finetuned_model


@pytest.fixture
def libraries(monkeypatch):
    names = ("torch", "datasets", "peft", "transformers", "langchain_huggingface")
    mocks = {name: MagicMock() for name in names}
    for name, mock in mocks.items():
        monkeypatch.setitem(sys.modules, name, mock)
    return mocks


@pytest.mark.parametrize("cuda", [True, False])
def test_training_uses_the_gpu_only_if_there_is_one(libraries, cuda, tmp_path):
    libraries["torch"].cuda.is_available.return_value = cuda
    config = LoRATrainingConfig(output_dir=str(tmp_path / "adapter"), load_in_4bit=cuda)
    result = finetune_lora(pd.DataFrame({"question": ["q"], "cypher": ["c"]}), config, callbacks=["mine"])
    transformers = libraries["transformers"]
    load = transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
    arguments = transformers.TrainingArguments.call_args.kwargs
    assert load["device_map"] == ("auto" if cuda else "cpu")
    assert "token" not in load  # True would demand a Hugging Face login even for public models
    assert arguments["use_cpu"] is not cuda
    assert "logging_dir" not in arguments  # removed in transformers 5
    assert transformers.Trainer.call_args.kwargs["callbacks"] == ["mine"]
    assert result.n_examples == 1


def test_missing_library_names_the_real_cause(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="The error was: .*torch"):
        finetune_lora(pd.DataFrame({"question": ["q"], "cypher": ["c"]}))


@pytest.mark.parametrize("supported, device_map", [(True, "auto"), (False, "cpu")])
def test_finetuned_model_answers_without_the_prompt(libraries, supported, device_map):
    torch = libraries["torch"]
    torch.cuda.is_available.return_value = False
    if not supported:
        torch.zeros.side_effect = TypeError("BFloat16 is not supported on MPS")
    load_finetuned_model("base", "adapter", load_in_4bit=False)
    transformers = libraries["transformers"]
    assert transformers.pipeline.call_args.kwargs["return_full_text"] is False
    assert transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs["device_map"] == device_map
