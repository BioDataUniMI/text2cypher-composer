from unittest.mock import MagicMock, patch

import pytest
from langchain_core.runnables import RunnableLambda

from text2cypher_composer import run
from text2cypher_composer.rag import build_retrieved, format_examples_text
from text2cypher_composer.rag_judge import ExampleJudgment, ExampleJudgments, judge_examples
from text2cypher_composer.techniques import RAGExpansionLevel
from text2cypher_composer.validation import CypherValidationReport


def _examples(n=3, with_output=False):
    out = []
    for i in range(n):
        e = {"id": f"1hop/question_{i}.txt", "question": f"Q{i}", "cypher": f"MATCH (n:L{i}) RETURN n", "distance": 0.1 * i}
        if with_output:
            e["output"] = f"OUT{i}"
        out.append(e)
    return out


def _fake_llm(respond):
    llm = MagicMock()
    chain = respond if callable(respond) else (lambda _: respond)
    llm.with_structured_output.return_value = RunnableLambda(chain)
    return llm


def _j(index, score, useful, reasoning="r"):
    return ExampleJudgment(index=index, relevance_score=score, useful=useful, reasoning=reasoning)


def test_format_examples_text_matches_the_historical_layout():
    text = format_examples_text(_examples(2, with_output=True))
    assert text == (
        "[Query natural language] Q0\n[Query Cypher] MATCH (n:L0) RETURN n\n[Output Neo4j] OUT0\n\n"
        "[Query natural language] Q1\n[Query Cypher] MATCH (n:L1) RETURN n\n[Output Neo4j] OUT1\n\n"
    )


def test_judge_reranks_and_filters():
    llm = _fake_llm(ExampleJudgments(judgments=[_j(0, 3, False), _j(1, 6, True), _j(2, 9, True)]))
    out = judge_examples(llm, "q", build_retrieved(_examples()))

    assert out["example_ids"] == ["1hop/question_2.txt", "1hop/question_1.txt"]
    assert out["original_example_ids"] == [f"1hop/question_{i}.txt" for i in range(3)]
    assert out["examples_text"].index("Q2") < out["examples_text"].index("Q1")
    assert "Q0" not in out["examples_text"]
    assert [j["kept"] for j in out["judgments"]] == [False, True, True]
    llm.with_structured_output.assert_called_once_with(ExampleJudgments, method="json_schema")


def test_judge_rerank_only_keeps_everything():
    llm = _fake_llm(ExampleJudgments(judgments=[_j(0, 3, False), _j(1, 6, True), _j(2, 9, True)]))
    out = judge_examples(llm, "q", build_retrieved(_examples()), filter_unhelpful=False)
    assert out["example_ids"] == [f"1hop/question_{i}.txt" for i in (2, 1, 0)]


def test_judge_filter_only_keeps_similarity_order():
    llm = _fake_llm(ExampleJudgments(judgments=[_j(0, 5, True), _j(1, 2, False), _j(2, 9, True)]))
    out = judge_examples(llm, "q", build_retrieved(_examples()), rerank=False)
    assert out["example_ids"] == ["1hop/question_0.txt", "1hop/question_2.txt"]


def test_judge_min_score_and_min_keep():
    llm = _fake_llm(ExampleJudgments(judgments=[_j(0, 4, True), _j(1, 2, False), _j(2, 6, True)]))
    out = judge_examples(llm, "q", build_retrieved(_examples()), min_score=7)
    assert out["example_ids"] == []
    assert out["examples_text"] == ""

    out = judge_examples(llm, "q", build_retrieved(_examples()), min_score=7, min_keep=2)
    assert out["example_ids"] == ["1hop/question_2.txt", "1hop/question_0.txt"]


def test_judge_treats_unjudged_examples_as_useless_and_ignores_bad_indices():
    llm = _fake_llm(ExampleJudgments(judgments=[_j(1, 8, True), _j(7, 10, True), _j(1, 0, False)]))
    out = judge_examples(llm, "q", build_retrieved(_examples()))
    assert out["example_ids"] == ["1hop/question_1.txt"]
    assert out["judgments"][0]["reasoning"] == "(not judged by the model)"


def test_judge_prompt_contains_question_and_candidates():
    captured = {}

    def _capture(prompt_value):
        captured["text"] = prompt_value.to_string()
        return ExampleJudgments(judgments=[])

    judge_examples(_fake_llm(_capture), "How many genes?", build_retrieved(_examples(2, with_output=True)), criteria="prefer counts")
    text = captured["text"]
    for needle in ("How many genes?", "[Example 0]", "[Example 1]", "MATCH (n:L1) RETURN n", "OUT1", "prefer counts"):
        assert needle in text


def test_judge_validates_arguments():
    llm = _fake_llm(ExampleJudgments(judgments=[]))
    with pytest.raises(ValueError):
        judge_examples(llm, "q", build_retrieved(_examples()), min_score=11)
    with pytest.raises(ValueError):
        judge_examples(llm, "q", {"examples_text": "x"})
    assert judge_examples(llm, "q", build_retrieved([]))["example_ids"] == []
    llm.with_structured_output.assert_not_called()


def _validation():
    return CypherValidationReport(
        syntax_valid=True, syntax_metadata=[], schema_score=1.0, schema_metadata=[],
        properties_score=1.0, properties_metadata=[],
    )


def _judge_llm():
    return _fake_llm(ExampleJudgments(judgments=[_j(0, 2, False), _j(1, 9, True), _j(2, 7, True)]))


def test_run_dry_run_uses_judged_examples_in_prompt():
    dataset = MagicMock()
    dataset.retrieve_examples.return_value = build_retrieved(_examples())
    with patch("text2cypher_composer.core.resolve_database", return_value=MagicMock()), \
         patch("text2cypher_composer.core._resolve_dataset", return_value=dataset), \
         patch("text2cypher_composer.core.resolve_pruning_model", return_value=_judge_llm()):
        result = run(
            input_NL="q", model=RunnableLambda(lambda _: "MATCH (n) RETURN n"), database={},
            technique="RAG", dataset="root", rag_judge=True, dry_run=True,
        )

    prompt = result.prompt[-1]["content"]
    assert "Q0" not in prompt
    assert prompt.index("Q1") < prompt.index("Q2")
    assert result.retrieved_examples["example_ids"] == ["1hop/question_1.txt", "1hop/question_2.txt"]
    assert len(result.retrieved_examples["judgments"]) == 3


def test_run_adaptive_rag_judges_each_rung_tried():
    levels = [
        (RAGExpansionLevel.MINIMAL, build_retrieved(_examples())),
        (RAGExpansionLevel.MODERATE, build_retrieved(_examples())),
        (RAGExpansionLevel.FULL, build_retrieved(_examples())),
    ]
    judge_llm = _judge_llm()
    with patch("text2cypher_composer.core.resolve_database", return_value=MagicMock()), \
         patch("text2cypher_composer.core._resolve_dataset", return_value=MagicMock()), \
         patch("text2cypher_composer.core.resolve_adaptive_rag_levels", return_value=levels), \
         patch("text2cypher_composer.core.resolve_pruning_model", return_value=judge_llm), \
         patch("text2cypher_composer.core.execute_cypher_with_warnings", return_value=([{"n": 1}], [])), \
         patch("text2cypher_composer.core.validate_cypher", return_value=_validation()):
        result = run(
            input_NL="q", model=RunnableLambda(lambda _: "MATCH (n) RETURN n"), database={},
            technique="RAG", dataset="root", adaptive_rag=True, rag_judge=True,
        )

    assert result.adaptive_rag_attempts == 1
    assert judge_llm.with_structured_output.call_count == 1
    assert "judgments" in result.retrieved_examples


@pytest.mark.parametrize(
    "kwargs",
    [
        {"technique": "vanilla", "rag_judge": True},
        {"technique": "RAG", "dataset": "root", "rag_judge_min_score": 5},
        {"technique": "RAG", "dataset": "root", "rag_judge_filter": False},
        {"technique": "RAG", "dataset": "root", "rag_judge": True, "rag_judge_rerank": False, "rag_judge_filter": False},
    ],
)
def test_run_rejects_invalid_rag_judge_combinations(kwargs):
    with pytest.raises(ValueError):
        run(input_NL="q", model=RunnableLambda(lambda _: ""), database={}, **kwargs)


def test_judgment_schema_puts_reasoning_before_the_score():
    fields = list(ExampleJudgment.model_fields)
    assert fields.index("reasoning") < fields.index("relevance_score") < fields.index("useful")


def _text_llm(answer, captured=None):
    def _respond(prompt_value):
        if captured is not None:
            captured["text"] = prompt_value.to_string()
        return answer
    return RunnableLambda(_respond)


def test_judge_text_method_parses_json_after_free_reasoning():
    answer = (
        "Example 0 is off topic. Example 2 is the closest.\n"
        "```json\n"
        '{"judgments": [{"index": 0, "reasoning": "a", "relevance_score": 1, "useful": false},'
        ' {"index": 1, "reasoning": "b", "relevance_score": 6, "useful": true},'
        ' {"index": 2, "reasoning": "c", "relevance_score": 9, "useful": true}]}\n'
        "```"
    )
    captured = {}
    out = judge_examples(_text_llm(answer, captured), "q", build_retrieved(_examples()), method="text")
    assert out["example_ids"] == ["1hop/question_2.txt", "1hop/question_1.txt"]
    assert '"judgments"' in captured["text"]


def test_judge_text_method_takes_the_last_valid_object():
    answer = (
        'Draft: {"judgments": [{"index": 0, "reasoning": "x", "relevance_score": 99, "useful": true}]}\n'
        'Final: {"judgments": [{"index": 0, "reasoning": "y", "relevance_score": 7, "useful": true}]}'
    )
    out = judge_examples(_text_llm(answer), "q", build_retrieved(_examples(1)), method="text")
    assert out["judgments"][0]["relevance_score"] == 7


def test_judge_text_method_raises_without_valid_json():
    with pytest.raises(ValueError):
        judge_examples(_text_llm("no json here"), "q", build_retrieved(_examples()), method="text")
    with pytest.raises(ValueError):
        judge_examples(_text_llm("x"), "q", build_retrieved(_examples()), method="xml")


def test_run_passes_rag_judge_method_and_rejects_it_without_rag_judge():
    answer = '{"judgments": [{"index": 1, "reasoning": "b", "relevance_score": 8, "useful": true}]}'
    dataset = MagicMock()
    dataset.retrieve_examples.return_value = build_retrieved(_examples())
    with patch("text2cypher_composer.core.resolve_database", return_value=MagicMock()), \
         patch("text2cypher_composer.core._resolve_dataset", return_value=dataset), \
         patch("text2cypher_composer.core.resolve_pruning_model", return_value=_text_llm(answer)):
        result = run(
            input_NL="q", model=RunnableLambda(lambda _: ""), database={}, technique="RAG",
            dataset="root", rag_judge=True, rag_judge_method="text", dry_run=True,
        )
    assert result.retrieved_examples["example_ids"] == ["1hop/question_1.txt"]
    with pytest.raises(ValueError):
        run(input_NL="q", model=RunnableLambda(lambda _: ""), database={}, technique="RAG",
            dataset="root", rag_judge_method="text")


def test_judge_max_keep_keeps_the_best_scored():
    llm = _fake_llm(ExampleJudgments(judgments=[_j(0, 3, True), _j(1, 9, True), _j(2, 6, True), _j(3, 8, True)]))
    out = judge_examples(llm, "q", build_retrieved(_examples(4)), filter_unhelpful=False, max_keep=2)
    assert out["example_ids"] == ["1hop/question_1.txt", "1hop/question_3.txt"]

    out = judge_examples(llm, "q", build_retrieved(_examples(4)), filter_unhelpful=False, rerank=False, max_keep=2)
    assert out["example_ids"] == ["1hop/question_1.txt", "1hop/question_3.txt"]

    with pytest.raises(ValueError):
        judge_examples(llm, "q", build_retrieved(_examples(4)), max_keep=0)
    with pytest.raises(ValueError):
        judge_examples(llm, "q", build_retrieved(_examples(4)), min_keep=3, max_keep=2)


_ALL_USELESS = ExampleJudgments(judgments=[_j(0, 3, False), _j(1, 1, False), _j(2, 2, False)])


def _capturing_llm(captured, response=_ALL_USELESS):
    def _respond(prompt_value):
        captured["text"] = prompt_value.to_string()
        return response
    return _fake_llm(_respond)


def test_max_keep_keeps_exactly_that_many_unless_filtering_is_explicit():
    out = judge_examples(_fake_llm(_ALL_USELESS), "q", build_retrieved(_examples()), max_keep=2)
    assert out["example_ids"] == ["1hop/question_0.txt", "1hop/question_2.txt"]
    out = judge_examples(
        _fake_llm(_ALL_USELESS), "q", build_retrieved(_examples()), max_keep=2, filter_unhelpful=True
    )
    assert out["example_ids"] == []


@pytest.mark.parametrize(
    "options, rerank_only",
    [
        ({"max_keep": 3}, True),
        ({"filter_unhelpful": False}, True),
        ({"max_keep": 2}, False),
        ({"max_keep": 3, "filter_unhelpful": True}, False),
        ({"max_keep": 3, "min_score": 5}, False),
        ({}, False),
    ],
)
def test_prompt_says_rerank_only_exactly_when_nothing_can_be_dropped(options, rerank_only):
    captured = {}
    out = judge_examples(_capturing_llm(captured), "q", build_retrieved(_examples()), **options)
    assert ("No example will be discarded" in captured["text"]) is rerank_only
    if rerank_only:
        assert out["example_ids"] == [f"1hop/question_{i}.txt" for i in (0, 2, 1)]


def _run_judged(dataset, judge_model=None, **options):
    with patch("text2cypher_composer.core.resolve_database", return_value=MagicMock()) as database, \
         patch("text2cypher_composer.core._resolve_dataset", return_value=dataset), \
         patch("text2cypher_composer.core.resolve_pruning_model", return_value=judge_model):
        try:
            return run(input_NL="q", model=RunnableLambda(lambda _: ""), database={}, technique="RAG",
                       dataset="root", rag_judge=True, dry_run=True, **options)
        except ValueError:
            database.assert_not_called()
            dataset.retrieve_examples.assert_not_called()
            raise


def _dataset(n_results=3):
    dataset = MagicMock(n_results=n_results)
    dataset.retrieve_examples.side_effect = lambda q, with_output, n_results=None: build_retrieved(
        _examples(n_results or dataset.n_results)
    )
    return dataset


def test_run_retrieves_n_retrieve_and_keeps_max_keep():
    dataset = _dataset(n_results=1)
    result = _run_judged(dataset, _fake_llm(_ALL_USELESS), rag_judge_n_retrieve=3, rag_judge_max_keep=2)
    dataset.retrieve_examples.assert_called_once_with("q", with_output=False, n_results=3)
    assert result.retrieved_examples["example_ids"] == ["1hop/question_0.txt", "1hop/question_2.txt"]


def test_run_only_reorders_when_n_retrieve_equals_max_keep():
    captured = {}
    result = _run_judged(_dataset(), _capturing_llm(captured), rag_judge_n_retrieve=3, rag_judge_max_keep=3)
    assert result.retrieved_examples["example_ids"] == [f"1hop/question_{i}.txt" for i in (0, 2, 1)]
    assert "No example will be discarded" in captured["text"]


@pytest.mark.parametrize(
    "options, message",
    [
        ({"rag_judge_n_retrieve": 3, "rag_judge_max_keep": 5}, "Cannot keep 5 examples"),
        ({"rag_judge_max_keep": 4}, "Cannot keep 4 examples"),  # against the dataset's n_results=3
        ({"rag_judge_n_retrieve": 0}, "must be >= 1"),
        ({"rag_judge_max_keep": 0}, "must be >= 1"),
        ({"rag_judge_n_retrieve": 3, "rag_judge_max_keep": 3, "rag_judge_rerank": False}, "change nothing"),
    ],
)
def test_run_rejects_bad_counts_before_touching_anything(options, message):
    with pytest.raises(ValueError, match=message):
        _run_judged(_dataset(), **options)


def test_run_rejects_n_retrieve_with_adaptive_rag_or_without_rag_judge():
    common = dict(input_NL="q", model=RunnableLambda(lambda _: ""), database={}, technique="RAG", dataset="root")
    with pytest.raises(ValueError, match="adaptive_rag"):
        run(**common, rag_judge=True, adaptive_rag=True, rag_judge_n_retrieve=5)
    with pytest.raises(ValueError, match="`rag_judge` is False"):
        run(**common, rag_judge_n_retrieve=5)
