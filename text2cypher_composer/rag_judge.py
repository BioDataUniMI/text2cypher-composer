"""LLM-as-a-judge over retrieved RAG examples: rerank them, and keep only the helpful ones.

`RAGDataset.retrieve_examples` ranks examples purely by embedding distance between the input
question and each example's NL question. That is a cheap, purely lexical/semantic-surface
signal: two questions can be phrased alike yet need very different Cypher (a count vs. a list,
a different relationship direction, a different hop depth), and a less similar-looking example
may be the one whose query pattern actually transfers. `judge_examples` asks a model to look at
each retrieved `(question, cypher[, output])` pair next to the input question and judge how
relevant and *useful* it is for writing the input question's Cypher query, then:

1. **reranks** the examples by that judgment (most useful first), and/or
2. **filters** out the ones it judged not useful (or scored below a threshold),

returning a `retrieved` dict in exactly the shape `run()` already consumes, so it plugs in
between retrieval and prompt construction without touching anything downstream. One LLM call
judges all the retrieved examples together (not one call per example), so the cost is a
single extra call per retrieval.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

from .rag import build_retrieved

_JUDGE_SYSTEM = (
    "You help a model that translates natural-language questions into Cypher queries for a "
    "Neo4j graph database. It will be shown a few example (question, Cypher query) pairs as "
    "few-shot demonstrations. Your job is to judge, for each candidate example, how relevant "
    "it is to the new question and how much it would actually help write the correct Cypher "
    "query for it: similar entities, labels, relationship types, properties, filters, "
    "aggregations, or query structure all count. Surface wording alone does not: an example "
    "phrased like the new question but needing a very different query is not helpful, and "
    "one phrased differently but sharing the query pattern is."
)

_JUDGE_TEMPLATE = """New question: {question}
{criteria_block}
Candidate examples:

{candidates}
Judge every candidate example above, using its index.{selection_note}"""

# Added to the prompt when no example can be dropped, so the judge only decides the order.
_RERANK_ONLY_NOTE = """

No example will be discarded: all of them will be shown to the model, ordered by your
`relevance_score`, highest first. So your task here is only to order them, not to select them.
Compare the examples with each other and use different scores whenever one is more helpful than
another."""


class ExampleJudgment(BaseModel):
    """A model's judgment of one retrieved RAG example."""

    index: int = Field(description="The candidate example's index, as shown in [Example <index>].")
    reasoning: str = Field(
        description="A short explanation, written before the score: what the example shares with the new question, and what it doesn't."
    )
    relevance_score: int = Field(
        description=(
            "How relevant and helpful this example is for writing the new question's Cypher "
            "query, from 0 (useless or misleading) to 10 (shows almost exactly the query needed)."
        ),
        ge=0,
        le=10,
    )
    useful: bool = Field(
        description="Whether including this example as a demonstration would help rather than distract."
    )


class ExampleJudgments(BaseModel):
    """A model's judgments of a set of retrieved RAG examples, one per example."""

    judgments: List[ExampleJudgment]


JUDGE_METHODS = ("json_schema", "text")

_TEXT_FORMAT_INSTRUCTIONS = """
Think it through first if you need to. Then end your answer with a single JSON object, and
nothing after it, in exactly this shape (one entry per candidate example):
{{"judgments": [{{"index": 0, "reasoning": "...", "relevance_score": 0, "useful": false}}]}}
`relevance_score` is an integer from 0 (useless or misleading) to 10 (shows almost exactly the
query needed); `useful` is whether including the example would help rather than distract."""


def _parse_text_judgments(text: str) -> ExampleJudgments:
    """Pull the last JSON object out of a free-text answer and validate it as `ExampleJudgments`.

    Tolerates reasoning before the JSON and Markdown code fences around it. Raises `ValueError`
    if no valid object is found.
    """
    decoder = json.JSONDecoder()
    candidates = []
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "judgments" in obj:
            candidates.append(obj)
    for obj in reversed(candidates):
        try:
            return ExampleJudgments.model_validate(obj)
        except ValidationError:
            continue
    raise ValueError(f"Could not find a valid judgments JSON object in the judge's answer: {text[:500]!r}")


def _format_candidates(examples: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for i, example in enumerate(examples):
        parts.append(f"[Example {i}]\n")
        parts.append(f"Question: {example['question']}\n")
        parts.append(f"Cypher: {example['cypher']}\n")
        if example.get("output") is not None:
            parts.append(f"Output: {example['output']}\n")
        parts.append("\n")
    return "".join(parts)


def judge_examples(
    llm: Any,
    question: str,
    retrieved: Dict[str, Any],
    rerank: bool = True,
    filter_unhelpful: Optional[bool] = None,
    min_score: Optional[int] = None,
    min_keep: int = 0,
    criteria: Optional[str] = None,
    method: str = "json_schema",
    max_keep: Optional[int] = None,
) -> Dict[str, Any]:
    """Judge, rerank, and/or filter the examples in `retrieved` with `llm` as the judge.

    Args:
        llm: the judge model. Must support `.with_structured_output()` — pass it through
            `llm.resolve_pruning_model` first (the same resolution `self_verification` uses).
        question: the input natural-language question.
        retrieved: what `RAGDataset.retrieve_examples` returned; must carry `examples`
            (the structured examples, in similarity order).
        rerank: if True, order the kept examples by the judge's `relevance_score`, highest
            first (ties keep their original similarity order). If False, keep similarity order.
        filter_unhelpful: if True, drop examples the judge marked `useful=False`; if False, don't.
            Default (`None`): True, unless `max_keep` is given: then the best `max_keep` examples
            are kept whatever their `useful` flag, so their number is exactly the one asked for.
        min_score: if given, also drop examples whose `relevance_score` is below it (0..10).
        min_keep: never keep fewer than this many examples: if filtering would leave fewer,
            the best-scored dropped ones are put back. 0 (default) allows an empty example
            block when nothing retrieved is judged helpful.
        criteria: optional free-text extra guidance for the judge.
        method: how the judge's answer is obtained. "json_schema" (default): output constrained
            by the provider via `.with_structured_output(..., method="json_schema")`. "text": the
            model answers freely and ends with a JSON object, which is extracted and validated
            afterwards. Use "text" for models whose judgments degrade under schema-constrained
            decoding (e.g. gpt-oss on Ollama); "text" only requires `.invoke()`.
        max_keep: how many examples to keep: the best by `relevance_score` (ties keep similarity
            order). With an explicit `filter_unhelpful=True` or a `min_score` fewer may be left.
            With `rerank=False` the survivors stay in similarity order.

    When nothing can be dropped (no filter, no `min_score`, and `max_keep` not below the number of
    retrieved examples) the judge only reorders, and its prompt says so.

    Returns:
        A new `retrieved` dict (same shape as `retrieve_examples`'s: `examples_text`,
        `example_ids`, `example_distances`, `examples`) holding only the kept examples in their
        final order, plus `judgments` — one dict per *originally* retrieved example
        (`id`, `original_rank`, `relevance_score`, `useful`, `reasoning`, `kept`) — and
        `original_example_ids`, the similarity-ordered ids before judging. An example the
        judge omitted is treated as score 0, not useful.
    """
    if min_score is not None and not 0 <= min_score <= 10:
        raise ValueError("`min_score` must be between 0 and 10.")
    if min_keep < 0:
        raise ValueError("`min_keep` must be >= 0.")
    if max_keep is not None and max_keep < 1:
        raise ValueError("`max_keep` must be >= 1.")
    if max_keep is not None and max_keep < min_keep:
        raise ValueError("`max_keep` must be >= `min_keep`.")
    if method not in JUDGE_METHODS:
        raise ValueError(f"`method` must be one of {JUDGE_METHODS}, got {method!r}.")
    if "examples" not in retrieved:
        raise ValueError(
            "`retrieved` has no structured `examples` to judge — pass what "
            "`RAGDataset.retrieve_examples` returns."
        )

    examples: List[Dict[str, Any]] = retrieved["examples"]
    original_ids = [e["id"] for e in examples]
    if not examples:
        return build_retrieved([], judgments=[], original_example_ids=[])

    if filter_unhelpful is None:
        filter_unhelpful = max_keep is None
    rerank_only = (
        rerank
        and not filter_unhelpful
        and min_score is None
        and (max_keep is None or max_keep >= len(examples))
    )

    criteria_block = f"\nAdditional guidance: {criteria}\n" if criteria else ""
    inputs = {
        "question": question,
        "criteria_block": criteria_block,
        "candidates": _format_candidates(examples),
        "selection_note": _RERANK_ONLY_NOTE if rerank_only else "",
    }
    if method == "json_schema":
        prompt = ChatPromptTemplate.from_messages([("system", _JUDGE_SYSTEM), ("human", _JUDGE_TEMPLATE)])
        chain = prompt | llm.with_structured_output(ExampleJudgments, method="json_schema")
        response: ExampleJudgments = chain.invoke(inputs)
    else:
        prompt = ChatPromptTemplate.from_messages(
            [("system", _JUDGE_SYSTEM), ("human", _JUDGE_TEMPLATE + _TEXT_FORMAT_INSTRUCTIONS)]
        )
        response = _parse_text_judgments((prompt | llm | StrOutputParser()).invoke(inputs))

    by_index: Dict[int, ExampleJudgment] = {}
    for judgment in response.judgments:
        if 0 <= judgment.index < len(examples) and judgment.index not in by_index:
            by_index[judgment.index] = judgment

    judgments: List[Dict[str, Any]] = []
    for i, example in enumerate(examples):
        j = by_index.get(i)
        judgments.append(
            {
                "id": example["id"],
                "original_rank": i,
                "relevance_score": j.relevance_score if j else 0,
                "useful": j.useful if j else False,
                "reasoning": j.reasoning if j else "(not judged by the model)",
                "kept": False,
            }
        )

    def _passes(j: Dict[str, Any]) -> bool:
        if filter_unhelpful and not j["useful"]:
            return False
        if min_score is not None and j["relevance_score"] < min_score:
            return False
        return True

    by_score = sorted(range(len(examples)), key=lambda i: (-judgments[i]["relevance_score"], i))
    kept = [i for i in range(len(examples)) if _passes(judgments[i])]
    if len(kept) < min_keep:
        for i in by_score:
            if len(kept) >= min_keep:
                break
            if i not in kept:
                kept.append(i)

    if max_keep is not None and len(kept) > max_keep:
        kept = sorted(kept, key=lambda i: (-judgments[i]["relevance_score"], i))[:max_keep]

    if rerank:
        kept.sort(key=lambda i: (-judgments[i]["relevance_score"], i))
    else:
        kept.sort()

    for i in kept:
        judgments[i]["kept"] = True

    return build_retrieved(
        [examples[i] for i in kept],
        judgments=judgments,
        original_example_ids=original_ids,
    )
