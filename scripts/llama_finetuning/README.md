# Fine-tuning Llama-3.1-8B

Scripts for the classic LoRA fine-tuning of `meta-llama/Llama-3.1-8B` on twt2C, fin2C and bio2C:
the model is trained on question/Cypher pairs only, then base and fine-tuned models are evaluated
with the `vanilla` and `Schema+RAG+O` prompts.

They differ from the library's `finetune_lora`: BF16 without quantization, up to 8192 tokens per
example (longer ones are dropped, not truncated), and base and fine-tuned models generate with the same code.

| File | What it does |
|---|---|
| `llama_build.py` | writes the training JSONL, dropping questions and Cypher found in the test set |
| `llama_train.py` | LoRA training; `--measure` only estimates time and memory |
| `llama_eval.py` | evaluates the base model, or the fine-tuned one with `--adapter` |
| `compare.py` | base vs fine-tuned on the same questions, with McNemar's test |
| `run_llama.sh` | all the steps above, for each dataset |
| `llama_common.py`, `llama_data.py`, `t2c_data.py` | shared code |

## Setup

```bash
pip install -e ".[rag,finetune]" "transformers>=4.56" langchain-ollama
ollama pull nomic-embed-text
```

The Llama repo is gated on Hugging Face: accept its license and log in first. `--measure` stops the
run if training would need more than 28 GiB of GPU memory or 12 hours (`--max-gib`, `--max-hours`).

The datasets are not in this repository. `T2C_DATA` must contain, for each dataset
(`twt2c`, `fin2c`, `bio2c`):

- `<dataset>_test_set_from_vanilla_minimal.csv`, the test set
- `<dataset>_rag_without_test_from_vanilla/`, the example pool, in the `RAGDataset` layout

Index each pool once, from this folder, with the collection name found in `CONFIG`:

```python
from t2c_data import NomicEmbeddings
from text2cypher_composer import RAGDataset

RAGDataset.index_from_root("<pool folder>", embedding_model=NomicEmbeddings(), collection_name="twt2c_nomic_clean_full")
```

Neo4j database names, Chroma collections and test set sizes are in `CONFIG` in `llama_data.py`.

## Run

```bash
export NEO4J_URI=... NEO4J_USERNAME=... NEO4J_PASSWORD=...
export T2C_DATA=/path/to/data LLAMA_FT_ROOT=/path/to/workdir
./run_llama.sh          # or: ./run_llama.sh twt2c
```

Results go to `$LLAMA_FT_ROOT/out/<dataset>/`, one `summary.json` per model and prompt.
