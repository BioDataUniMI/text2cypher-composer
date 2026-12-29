"""Turns a canvas graph into arguments for `text2cypher_composer.run()`.

Widgets aren't executed one by one: `run()` stays the only implementation of the pipeline, so
the app always gives the same results as the library. Each "Generate Cypher" widget defines
one pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from pydantic import BaseModel, Field

from ..techniques import SchemaMode, Technique
from .benchmark import path_of as benchmark_path
from .catalog import COMPONENT_MODES, NLP_MODES, PRUNING_MODES, WIDGETS_BY_TYPE


# a provider's model id, or the arguments of the function in "loader"
ModelSpec = Union[str, Dict[str, Any]]

# `run()` arguments that hold a model
MODEL_OPTIONS = ("rag_judge_model", "verification_model")


class Node(BaseModel):
    id: str
    type: str
    params: Dict[str, Any] = Field(default_factory=dict)


class Edge(BaseModel):
    source: str
    target: str


class Graph(BaseModel):
    nodes: List[Node]
    edges: List[Edge] = Field(default_factory=list)


@dataclass
class Issue:
    node_id: str
    message: str


@dataclass
class Pipeline:
    """One compiled pipeline.

    `options` are plain-valued `run()` arguments; the arguments that need an object built
    (database, dataset, models, spaCy pipeline, IE engine) are kept as plain descriptions.
    """

    generate_id: str
    node_ids: List[str] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)
    technique: Optional[str] = None
    question: str = ""
    benchmark: Optional[Dict[str, Any]] = None  # replaces the question
    model: ModelSpec = ""
    database: Dict[str, str] = field(default_factory=dict)
    dataset: Optional[Dict[str, Any]] = None
    spacy_model: Optional[str] = None
    uses_ie_engine: bool = False
    preview: bool = False  # only the prompt is wanted: nothing is generated
    options: Dict[str, Any] = field(default_factory=dict)


# arguments that only make sense when there is a real generation to retry
RETRY_OPTIONS = {
    "rescue_prompt",
    "max_retries",
    "cascade_mode",
    "cascade_strategy",
    "skip_narrow_schema_filter",
    "adaptive_rag",
    "self_verification",
    "verification_model",
    "verification_criteria",
}


AFTER_RETRIES = "Connect this after the last Retry widget."


class _Compiler:
    def __init__(self, graph: Graph):
        self.nodes = {n.id: n for n in graph.nodes}
        for node in graph.nodes:
            if node.type not in WIDGETS_BY_TYPE:
                raise ValueError(f"Unknown widget type: {node.type!r}")
        self.edges = [e for e in graph.edges if e.source in self.nodes and e.target in self.nodes]

    def compile(self) -> List[Pipeline]:
        return [self._pipeline(n) for n in self.nodes.values() if n.type == "generate"]

    def _param(self, node: Node, name: str) -> Any:
        """A setting's value, with blanks normalized to None and the catalog's default applied."""
        spec = next(f for f in WIDGETS_BY_TYPE[node.type]["fields"] if f["name"] == name)
        value = node.params.get(name, spec["default"])
        if isinstance(value, str):
            value = value if spec["kind"] == "password" else value.strip()
        return None if value == "" else value

    def _inputs(self, pipeline: Pipeline, node: Node) -> Dict[str, Node]:
        """`node`'s connected inputs by type, recording missing, duplicate and invalid ones."""
        widget = WIDGETS_BY_TYPE[node.type]
        found: Dict[str, Node] = {}
        for edge in self.edges:
            if edge.target != node.id:
                continue
            source = self.nodes[edge.source]
            kind = WIDGETS_BY_TYPE[source.type]["output"]
            if kind not in widget["required"] + widget["optional"]:
                pipeline.issues.append(
                    Issue(node.id, f"{WIDGETS_BY_TYPE[source.type]['label']} can't connect to {widget['label']}.")
                )
            elif kind in found:
                pipeline.issues.append(Issue(node.id, f"Only one {kind} can be connected."))
            else:
                found[kind] = source
                if source.id not in pipeline.node_ids:
                    pipeline.node_ids.append(source.id)
        for kind in widget["required"]:
            if kind not in found:
                pipeline.issues.append(Issue(node.id, f"Connect a {kind}."))
        return found

    def _pipeline(self, generate: Node) -> Pipeline:
        p = Pipeline(generate_id=generate.id, node_ids=[generate.id])
        inputs = self._inputs(p, generate)

        if "question" in inputs:
            source = inputs["question"]
            if source.type == "benchmark":
                p.benchmark = {name: self._param(source, name) for name in ("name", "limit", "k")}
                p.benchmark["k"] = p.benchmark["k"] or 1
                if not p.benchmark["name"]:
                    p.issues.append(Issue(source.id, "Upload or choose a benchmark."))
            else:
                p.question = self._param(source, "text") or ""
                if not p.question:
                    p.issues.append(Issue(source.id, "Write a question."))
        if "model" in inputs:
            p.model = self._model(p, inputs["model"])
        if "database" in inputs:
            p.database = self._database(inputs["database"])
        if "schema" in inputs:
            self._schema(p, inputs["schema"], inputs.get("database"))
        with_output = self._examples(p, inputs["examples"]) if "examples" in inputs else False

        p.technique = {
            (False, False): Technique.VANILLA,
            (True, False): Technique.SCHEMA,
            (False, True): Technique.RAG_O if with_output else Technique.RAG,
            (True, True): Technique.SCHEMA_RAG_O if with_output else Technique.SCHEMA_RAG,
        }[("schema" in inputs, "examples" in inputs)].value

        self._retry_chain(p, generate)
        self._check_structured_output(p, generate)
        return p

    def _check_structured_output(self, p: Pipeline, generate: Node) -> None:
        """Local models only write text: they can't fill in the forms some steps ask for."""

        def is_local(spec: ModelSpec) -> bool:
            return isinstance(spec, dict) and spec["loader"] != "load_endpoint_model"

        def report(type: str, message: str) -> None:
            for node_id in p.node_ids:
                if self.nodes[node_id].type == type:
                    p.issues.append(Issue(node_id, message))

        if p.options.get("schema_mode") == SchemaMode.LLM_PRUNING.value and is_local(p.model):
            report("schema", "Mode llm_pruning doesn't work with a Local model.")
        if p.options.get("self_verification") and is_local(p.options.get("verification_model", p.model)):
            report("verification", "Self-verification doesn't work with a Local model: connect another one to it.")
        judge = p.options.get("rag_judge_model", p.model)
        if p.options.get("rag_judge") and p.options.get("rag_judge_method") != "text" and is_local(judge):
            report("rag_judge", "With a Local model, set RAG judge's answer format to text.")

    def _model(self, p: Pipeline, node: Node) -> ModelSpec:
        def get(*names: str) -> Dict[str, Any]:
            values = {name: self._param(node, name) for name in names}
            return {k: v for k, v in values.items() if v is not None}

        if node.type == "endpoint":
            spec = {"loader": "load_endpoint_model", **get("model", "base_url", "api_key", "max_tokens")}
            if not str(spec.get("base_url", "")).startswith(("http://", "https://")):
                p.issues.append(Issue(node.id, "The address must start with http:// or https://."))
            chosen = "model" in spec
        elif node.type == "local_model":
            chosen = bool(self._param(node, "model_id"))
            if self._param(node, "adapter_path") and self._param(node, "adapter_from") == "finetune_lora":
                values = get("model_id", "adapter_path", "load_in_4bit", "max_new_tokens")
                spec = {"loader": "load_finetuned_model", "base_model": values.pop("model_id", ""), **values}
            else:
                names = ("model_id", "adapter_path", "prompt_format", "trust_remote_code", "revision", "max_new_tokens")
                spec = {"loader": "load_local_model", **get(*names)}
        else:
            chosen = bool(self._param(node, "model"))
            spec = self._param(node, "model") or ""
        if not chosen:
            p.issues.append(Issue(node.id, "Choose a model."))
        return spec

    def _database(self, node: Node) -> Dict[str, str]:
        values = {k: self._param(node, k) for k in ("uri", "username", "password", "database")}
        return {k: v for k, v in values.items() if v}

    def _schema(self, p: Pipeline, node: Node, generate_db: Optional[Node]) -> None:
        inputs = self._inputs(p, node)
        if generate_db and "database" in inputs and inputs["database"].id != generate_db.id:
            p.issues.append(Issue(node.id, "Schema and Generate Cypher must use the same Neo4j widget."))
        mode = self._param(node, "schema_mode")
        p.options["schema_mode"] = mode
        if mode in COMPONENT_MODES:
            components = self._param(node, "schema_components")
            if not components:
                p.issues.append(Issue(node.id, "Choose at least one element to match on."))
            p.options["schema_components"] = components
        if mode == SchemaMode.SIMILARITY.value:
            p.options["similarity_threshold"] = self._param(node, "similarity_threshold")
        if mode in NLP_MODES:
            p.spacy_model = self._param(node, "spacy_model")
            if not p.spacy_model:
                p.issues.append(Issue(node.id, f"Mode {mode} needs a spaCy pipeline."))
        p.uses_ie_engine = mode == SchemaMode.IE_EXTRACTION.value

    def _examples(self, p: Pipeline, node: Node) -> bool:
        """Compile the retrieval branch; returns whether examples include their output."""
        judge = None
        if node.type == "rag_judge":
            judge = node
            inputs = self._inputs(p, judge)
            self._judge(p, judge, inputs)
            if "examples" not in inputs:
                return False
            node = inputs["examples"]
            if node.type == "rag_judge":
                p.issues.append(Issue(judge.id, "Only one RAG judge can be used."))
                return False
        inputs = self._inputs(p, node)
        if "dataset" in inputs:
            dataset = inputs["dataset"]
            p.dataset = {k: self._param(dataset, k) for k in ("root", "collection_name", "n_results")}
            p.dataset = {k: v for k, v in p.dataset.items() if v is not None}
            if "root" not in p.dataset:
                p.issues.append(Issue(dataset.id, "Choose the dataset's folder."))
            keep = p.options.get("rag_judge_max_keep")
            retrieve = p.options.get("rag_judge_n_retrieve") or p.dataset.get("n_results", 3)
            if judge and keep and keep > retrieve:
                p.issues.append(Issue(judge.id, f"Can't keep {keep} examples out of {retrieve} retrieved."))
        return bool(self._param(node, "with_output"))

    def _judge(self, p: Pipeline, node: Node, inputs: Dict[str, Node]) -> None:
        p.options["rag_judge"] = True
        for spec in WIDGETS_BY_TYPE["rag_judge"]["fields"]:
            value = self._param(node, spec["name"])
            if value is not None and value != spec["default"]:
                p.options[spec["name"]] = value
        if "model" in inputs:
            p.options["rag_judge_model"] = self._model(p, inputs["model"])

    def _retry_chain(self, p: Pipeline, generate: Node) -> None:
        """Follow the Retry widgets downstream of `generate`, up to the Output and Save ones."""
        current, seen = generate, {generate.id}
        chain: List[Node] = []
        view_types: Set[str] = set()
        while True:
            targets = [self.nodes[e.target] for e in self.edges if e.source == current.id]
            steps = [t for t in targets if WIDGETS_BY_TYPE[t.type]["category"] == "Retry"]
            views = [t for t in targets if WIDGETS_BY_TYPE[t.type]["category"] in ("Output", "Save")]
            view_types |= {v.type for v in views}
            for view in views:
                p.node_ids.append(view.id)
                if not WIDGETS_BY_TYPE[view.type]["multiple"]:
                    self._inputs(p, view)
                if steps:
                    p.issues.append(Issue(view.id, AFTER_RETRIES))
            if not steps:
                break
            if len(steps) > 1:
                p.issues.append(Issue(current.id, "Retry widgets must follow one another, not branch."))
                p.node_ids.extend(s.id for s in steps if s.id not in p.node_ids)
                break
            current = steps[0]
            if current.id in seen:
                p.issues.append(Issue(current.id, "Widgets can't form a loop."))
                break
            seen.add(current.id)
            p.node_ids.append(current.id)
            chain.append(current)
        p.preview = view_types == {"prompt_view"} and p.benchmark is None
        for node in chain:
            self._retry(p, node, self._inputs(p, node))
        self._check_retries(p, chain)

    def _retry(self, p: Pipeline, node: Node, inputs: Dict[str, Node]) -> None:
        if node.type == "rescue":
            p.options["rescue_prompt"] = True
            p.options["max_retries"] = self._param(node, "max_retries") or 1
        elif node.type == "cascade":
            p.options["cascade_mode"] = True
            p.options["cascade_strategy"] = self._param(node, "cascade_strategy")
            p.options["skip_narrow_schema_filter"] = bool(self._param(node, "skip_narrow_schema_filter"))
        elif node.type == "adaptive_rag":
            p.options["adaptive_rag"] = True
        elif node.type == "verification":
            p.options["self_verification"] = True
            criteria = self._param(node, "verification_criteria")
            if criteria:
                p.options["verification_criteria"] = criteria
            if "model" in inputs:
                p.options["verification_model"] = self._model(p, inputs["model"])

    def _check_retries(self, p: Pipeline, chain: List[Node]) -> None:
        """The combinations `run()` rejects, reported on the widget that causes them."""
        strategies = [n for n in chain if n.type != "verification"]
        if len(strategies) > 1:  # where to connect the outputs depends on which one is kept
            p.issues = [i for i in p.issues if i.message != AFTER_RETRIES]
        for extra in strategies[1:]:
            first, second = (WIDGETS_BY_TYPE[n.type]["label"] for n in (strategies[0], extra))
            p.issues.append(Issue(extra.id, (
                f"It can't be used together with {first}: they are alternative ways to retry. Remove one of them."
                if first != second else f"Only one {second} can be used."
            )))
        verifications = [n for n in chain if n.type == "verification"]
        for extra in verifications[1:]:
            p.issues.append(Issue(extra.id, "Only one Self-verification can be used."))
        types: Set[str] = {n.type for n in chain}
        for node in chain:
            if node.type == "cascade" and p.options.get("schema_mode") not in PRUNING_MODES:
                p.issues.append(Issue(node.id, "It needs a Schema widget with a pruning mode, like exact_match."))
            elif node.type == "adaptive_rag" and p.technique in (Technique.VANILLA.value, Technique.SCHEMA.value):
                p.issues.append(Issue(node.id, "Adaptive RAG needs a Retriever."))
            elif node.type == "adaptive_rag" and "rag_judge_n_retrieve" in p.options:
                p.issues.append(Issue(node.id, "Adaptive RAG sets how many examples to retrieve: clear it in RAG judge."))
            elif node.type == "verification" and not types & {"rescue", "cascade"}:
                p.issues.append(Issue(node.id, "Self-verification needs Rescue or Cascade."))


def compile_graph(graph: Graph) -> List[Pipeline]:
    """Compile every pipeline on the canvas. Problems are reported in each pipeline's `issues`."""
    return _Compiler(graph).compile()


def compile_model(node: Node) -> Tuple[ModelSpec, List[Issue]]:
    """One model widget, on its own."""
    if node.type not in WIDGETS_BY_TYPE or WIDGETS_BY_TYPE[node.type]["output"] != "model":
        raise ValueError("This widget isn't a model.")
    p = Pipeline(generate_id="")
    return _Compiler(Graph(nodes=[node]))._model(p, node), p.issues


def run_options(pipeline: Pipeline) -> Dict[str, Any]:
    """The plain arguments for `run()`. A preview is a `dry_run`, which doesn't allow retries."""
    if not pipeline.preview:
        return dict(pipeline.options)
    options = {k: v for k, v in pipeline.options.items() if k not in RETRY_OPTIONS}
    return {**options, "dry_run": True}


def to_python(pipeline: Pipeline) -> str:
    """The script equivalent to `pipeline`. Passwords and keys are never written out."""
    benchmark = pipeline.benchmark
    imports = ["evaluate_technique"] if benchmark else ["run", "show"]
    lines: List[str] = []
    uses_env = False

    def model(spec: ModelSpec, name: str) -> str:
        """The expression for `spec`, after writing the lines that load it."""
        nonlocal uses_env
        if isinstance(spec, str):
            return repr(spec)
        values = {k: repr(v) for k, v in spec.items() if k != "loader"}
        if "api_key" in values:
            values["api_key"] = "os.environ['MODEL_API_KEY']"
            uses_env = True
        if spec["loader"] not in imports:
            imports.insert(0, spec["loader"])
        lines.append(f"{name} = {spec['loader']}({', '.join(f'{k}={v}' for k, v in values.items())})")
        return name

    args: List[str] = [
        "df" if benchmark else f"input_NL={pipeline.question!r}",
        f"model={model(pipeline.model, 'model')}",
    ]
    database = [f"    {k!r}: {v!r}," for k, v in pipeline.database.items() if k != "password"]
    if "password" in pipeline.database:
        database.append("    'password': os.environ['NEO4J_PASSWORD'],")
    if database:
        lines += ["database = {", *database, "}"]
        args.append("database=database")
    else:
        args.append("database={},  # from the NEO4J_* environment variables")
    args.append(f"technique={pipeline.technique!r}")
    if pipeline.dataset is not None:
        imports.insert(0, "RAGDataset")
        root = pipeline.dataset.get("root", "")
        extra = "".join(f", {k}={v!r}" for k, v in pipeline.dataset.items() if k != "root")
        lines.append(f"dataset = RAGDataset.from_root({root!r}{extra})")
        args.append("dataset=dataset")
    if pipeline.spacy_model:
        lines.append(f"nlp = spacy.load({pipeline.spacy_model!r})")
        args.append("nlp=nlp")
    if pipeline.uses_ie_engine:
        imports.append("schemalink_ie_engine")
        args.append("ie_engine=schemalink_ie_engine()")
    for key, value in run_options(pipeline).items():
        args.append(f"{key}={model(value, key) if key in MODEL_OPTIONS else repr(value)}")

    if benchmark:
        args.append(f"k={benchmark['k']}")
        lines.append(f"df = pd.read_json({str(benchmark_path(benchmark['name']))!r})")
        if benchmark["limit"]:
            lines.append(f"df = df.sample(min({benchmark['limit']}, len(df)), random_state=42).sort_index()")

    header = []
    if "password" in pipeline.database or uses_env:
        header += ["import os", ""]
    if pipeline.spacy_model:
        header += ["import spacy"]
    if benchmark:
        header.append("import pandas as pd")
    header.append(f"from text2cypher_composer import {', '.join(imports)}")
    body = [f"    {a}" if "  #" in a else f"    {a}," for a in args]
    return "\n".join([
        *header, "", *lines,
        *(["report = evaluate_technique("] if benchmark else ["result = run("]),
        *body, ")", "print(report.summary)" if benchmark else "show(result)", "",
    ])
