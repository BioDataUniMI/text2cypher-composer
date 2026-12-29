"""The widgets available on the canvas: their settings, and what connects to what.

This is the single source of truth for the frontend, which renders its toolbox, settings
forms and connection rules from it. `compiler.py` gives the widgets their meaning.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..techniques import CascadeStrategy, SchemaMode, list_schema_components, list_schema_modes

# schema modes with something to prune: the ones `cascade_mode` accepts
PRUNING_MODES = [m for m in list_schema_modes() if m not in (SchemaMode.SCHEMA.value, SchemaMode.ENHANCED.value)]
NLP_MODES = [SchemaMode.NER_EXACT_MATCH.value, SchemaMode.SIMILARITY.value]
COMPONENT_MODES = [
    SchemaMode.EXACT_MATCH.value,
    SchemaMode.NER_EXACT_MATCH.value,
    SchemaMode.IE_EXTRACTION.value,
]

# offered only when the providers can't be asked (see models.py)
FALLBACK_MODELS = ["gpt-4o", "gpt-4o-mini", "claude-sonnet-5", "gemini-2.5-flash", "deepseek-chat"]


def _field(name: str, label: str, kind: str, default: Any = None, **extra: Any) -> Dict[str, Any]:
    """`kind` is one of text, textarea, password, number, boolean, select, multiselect, column, model,
    endpoint_model, benchmark.

    A "column" is one of the last result's columns, a "model" one of the providers' models,
    an "endpoint_model" one of those served at the widget's `base_url`. Fields marked `private` are
    never saved: secrets, and choices that a pipeline received from someone else mustn't make.
    """
    return {"name": name, "label": label, "kind": kind, "default": default, **extra}


def _widget(
    type: str,
    label: str,
    category: str,
    description: str,
    output: Optional[str] = None,
    required: Optional[List[str]] = None,
    optional: Optional[List[str]] = None,
    fields: Optional[List[Dict[str, Any]]] = None,
    multiple: bool = False,
) -> Dict[str, Any]:
    return {
        "type": type,
        "label": label,
        "category": category,
        "description": description,
        "output": output,
        "required": required or [],
        "optional": optional or [],
        "fields": fields or [],
        "multiple": multiple,  # whether it takes several connections of the same kind
    }


def _save_fields(*formats: str) -> List[Dict[str, Any]]:
    return [
        _field("filename", "File name", "text", "", help="Empty: the pipeline's name."),
        _field("format", "Format", "select", formats[0], options=list(formats)),
        _field("auto", "Save after every run", "boolean", False),
    ]


CATEGORIES = ["Input", "Schema", "RAG", "Generation", "Retry", "Output", "Save"]

WIDGETS: List[Dict[str, Any]] = [
    _widget(
        "question", "Question", "Input", "The natural-language question to translate.",
        output="question",
        fields=[_field("text", "Question", "textarea", "", placeholder="How many genes are there?")],
    ),
    _widget(
        "benchmark", "Benchmark", "Input",
        "A set of questions with their correct queries. Connect it in place of Question to evaluate "
        "the pipeline on all of them.",
        output="question",
        fields=[
            _field("name", "Benchmark", "benchmark", ""),
            _field("limit", "Questions to use", "number", None, min=1, help="A random sample, always the same. Empty: all."),
            _field("k", "Attempts per question", "number", 1, min=1, help="With more than one you also get pass@2, pass@3..."),
        ],
    ),
    _widget(
        "neo4j", "Neo4j", "Input",
        "The graph database. Empty fields use the connection saved in the top bar or, without one, the NEO4J_* environment variables.",
        output="database",
        fields=[
            _field("uri", "URI", "text", "", placeholder="neo4j+s://host:7687"),
            _field("username", "Username", "text", ""),
            _field("password", "Password", "password", "", private=True, help="Never saved with the pipeline."),
            _field("database", "Database", "text", ""),
        ],
    ),
    _widget(
        "model", "Model", "Input",
        "The LLM to use. API keys are read from the environment the app was started in.",
        output="model",
        fields=[_field("model", "Model id", "model", "gpt-4o-mini", options=FALLBACK_MODELS)],
    ),
    _widget(
        "endpoint", "Model endpoint", "Input",
        "A model behind an OpenAI-compatible API: Ollama, LM Studio, vLLM, llama.cpp, OpenRouter, Azure and others.",
        output="model",
        fields=[
            _field(
                "base_url", "Address", "text", "http://localhost:11434/v1",
                help="Usually ends in /v1. Ollama: port 11434, LM Studio: 1234, vLLM: 8000, llama.cpp: 8080.",
            ),
            _field("api_key", "API key", "password", "", private=True, help="Only if the server wants one. Never saved."),
            _field("model", "Model", "endpoint_model", ""),
            _field("max_tokens", "Longest answer, tokens", "number", 1024, min=1, help="Raise it for reasoning models."),
        ],
    ),
    _widget(
        "local_model", "Local model", "Input",
        "A Hugging Face model run by the app itself, on the computer it was started on. "
        "It needs a GPU to be fast, and time to load on its first run.",
        output="model",
        fields=[
            _field("model_id", "Model", "text", "", placeholder="Qwen/Qwen2.5-Coder-1.5B-Instruct", help="Hugging Face id or local folder."),
            _field("adapter_path", "LoRA adapter", "text", "", placeholder="/path/to/adapter", help="Optional folder."),
            _field(
                "adapter_from", "Adapter trained with", "select", "finetune_lora", options=["finetune_lora", "other"],
                help="Only used with an adapter: finetune_lora ones are loaded with load_finetuned_model.",
            ),
            _field("load_in_4bit", "Load in 4 bits (NVIDIA only)", "boolean", False, show_if={"adapter_from": ["finetune_lora"]}),
            _field("prompt_format", "Prompt format", "select", "auto", options=["auto", "chat", "plain"]),
            _field("max_new_tokens", "Longest answer, tokens", "number", 512, min=1),
            _field(
                "trust_remote_code", "Allow code from the model's repository", "boolean", False, private=True,
                help="Runs Python code downloaded with the model: read it first. Never saved.",
            ),
            _field("revision", "Revision", "text", "", help="Branch, tag or commit. Empty: the latest."),
        ],
    ),
    _widget(
        "dataset", "RAG dataset", "Input", "An already indexed dataset of question/Cypher examples.",
        output="dataset",
        fields=[
            _field(
                "root", "Folder", "text", "", placeholder="/path/to/dataset",
                help="Must contain chroma_db/ and CypherQueries/ (and Neo4jOutputs/ to include outputs).",
            ),
            _field("collection_name", "Collection", "text", "my_collection"),
            _field("n_results", "Examples to retrieve", "number", 3, min=1),
        ],
    ),
    _widget(
        "schema", "Schema", "Schema", "Extracts the graph schema and optionally prunes it to the question.",
        output="schema", required=["database"],
        fields=[
            _field(
                "schema_mode", "Mode", "select", "schema", options=list_schema_modes(),
                help="Every mode except schema first collects statistics on all properties. On a large "
                "graph this can take minutes, but only the first time after starting the app.",
            ),
            _field(
                "schema_components", "Match on", "multiselect", ["entity_types"],
                options=list_schema_components(), show_if={"schema_mode": COMPONENT_MODES},
            ),
            _field(
                "similarity_threshold", "Similarity threshold", "number", 0.5, min=0, max=1, step=0.05,
                show_if={"schema_mode": [SchemaMode.SIMILARITY.value]},
            ),
            _field(
                "spacy_model", "spaCy pipeline", "text", "", placeholder="en_core_web_md",
                help="Must be installed. Similarity needs word vectors, NER needs an entity recognizer.",
                show_if={"schema_mode": NLP_MODES},
            ),
        ],
    ),
    _widget(
        "retriever", "Retriever", "RAG", "Finds the examples most similar to the question.",
        output="examples", required=["dataset"],
        fields=[
            _field("with_output", "Include each example's output (+O)", "boolean", False),
        ],
    ),
    _widget(
        "rag_judge", "RAG judge", "RAG",
        "An LLM scores the retrieved examples, then reorders and filters them. "
        "Uses the generation model unless another one is connected.",
        output="examples", required=["examples"], optional=["model"],
        fields=[
            _field("rag_judge_n_retrieve", "Retrieve", "number", None, min=1, help="Empty: the dataset's setting."),
            _field("rag_judge_max_keep", "Keep at most", "number", None, min=1, help="Empty: no limit."),
            _field("rag_judge_min_score", "Minimum score (0-10)", "number", None, min=0, max=10),
            _field("rag_judge_min_keep", "Keep at least", "number", 0, min=0),
            _field("rag_judge_rerank", "Reorder by score", "boolean", True),
            _field("rag_judge_criteria", "Extra criteria", "textarea", ""),
            _field("rag_judge_method", "Answer format", "select", "json_schema", options=["json_schema", "text"]),
        ],
    ),
    _widget(
        "generate", "Generate Cypher", "Generation",
        "Writes the query, runs it and validates it. The technique follows from what is connected: "
        "nothing (vanilla), a schema, examples, or both.",
        output="result", required=["question", "database", "model"], optional=["schema", "examples"],
        fields=[_field("name", "Pipeline name", "text", "", help="Tells pipelines apart. Empty: the technique.")],
    ),
    _widget(
        "rescue", "Rescue", "Retry", "Asks the model to fix a query that failed or returned nothing.",
        output="result", required=["result"],
        fields=[_field("max_retries", "Attempts", "number", 1, min=1)],
    ),
    _widget(
        "cascade", "Cascade", "Retry", "Starts from a heavily pruned schema and widens it after each failure. Needs a Schema widget with a pruning mode, "
        "like exact_match, and replaces Rescue.",
        output="result", required=["result"],
        fields=[
            _field("cascade_strategy", "Strategy", "select", "standard", options=[s.value for s in CascadeStrategy]),
            _field("skip_narrow_schema_filter", "Skip the narrowest level", "boolean", False),
        ],
    ),
    _widget(
        "adaptive_rag", "Adaptive RAG", "Retry", "Retrieves more examples after each failure. Needs a Retriever, and replaces Rescue.",
        output="result", required=["result"],
    ),
    _widget(
        "verification", "Self-verification", "Retry",
        "A model checks that the query really answers the question. Needs Rescue or Cascade. "
        "Uses the generation model unless another one is connected.",
        output="result", required=["result"], optional=["model"],
        fields=[_field("verification_criteria", "Extra criteria", "textarea", "")],
    ),
    _widget("prompt_view", "Prompt", "Output", "The exact messages sent to the model. If this is the only output, Run stops here, without generating a query.", required=["result"]),
    _widget("cypher_view", "Cypher", "Output", "The final query.", required=["result"]),
    _widget("table_view", "Table", "Output", "The rows returned by Neo4j.", required=["result"]),
    _widget(
        "chart_view", "Chart", "Output", "Picks a chart that suits the rows returned by Neo4j.", required=["result"],
        fields=[
            _field("chart_type", "Type", "select", "auto", options=["auto", "number", "bar", "line", "scatter", "histogram"]),
            _field("x", "Labels / X", "column", "", show_if={"chart_type": ["bar", "line", "scatter"]}),
            _field("y", "Values / Y", "column", "", show_if={"chart_type": ["bar", "line", "scatter", "histogram"]}),
        ],
    ),
    _widget(
        "compare", "Compare", "Output",
        "Compares the results, queries and costs of the pipelines connected to it.",
        required=["result"], multiple=True,
    ),
    _widget(
        "metrics_view", "Benchmark metrics", "Output",
        "How often the pipeline gives the right answer, and how close it gets, on a benchmark.",
        required=["result"],
    ),
    _widget("validation_view", "Validation", "Output", "CyVer's report and Neo4j's errors.", required=["result"]),
    _widget(
        "save_data", "Save data", "Save",
        "Downloads the rows returned by Neo4j or, for a benchmark, every question with its metrics.",
        required=["result"], fields=_save_fields("csv", "xlsx", "json"),
    ),
    _widget(
        "save_chart", "Save chart", "Save", "Downloads the chart that suits the result.",
        required=["result"], fields=_save_fields("png", "svg"),
    ),
    _widget(
        "save_run", "Save run", "Save",
        "Downloads everything about the run: result, queries, prompts, metrics, the pipeline and its Python code.",
        required=["result"], fields=_save_fields("json"),
    ),
]

WIDGETS_BY_TYPE: Dict[str, Dict[str, Any]] = {w["type"]: w for w in WIDGETS}
