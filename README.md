# text2cypher-composer

<img src="https://raw.githubusercontent.com/BioDataUniMI/text2cypher-composer/main/webapp/public/logo.svg" alt="Text2Cypher-Composer logo: a speech bubble holding a graph of four coloured nodes" width="140">

[![PyPI](https://img.shields.io/pypi/v/text2cypher-composer?label=PyPI&logo=pypi)](https://pypi.org/project/text2cypher-composer/)
[![Pypi total project downloads](https://static.pepy.tech/badge/text2cypher-composer)](https://pepy.tech/project/text2cypher-composer)

[![GitHub Action: Publish to PyPI](https://github.com/BioDataUniMI/text2cypher-composer/actions/workflows/publish.yml/badge.svg)](https://github.com/BioDataUniMI/text2cypher-composer/actions/workflows/publish.yml)

<!-- Quality/coverage badges below are placeholders — this project isn't registered on
     SonarCloud/Codacy yet. Replace the project key / badge ID in each URL (and set up the
     corresponding integration) before relying on them; until then they'll show as
     broken/"unknown". Coveralls' URL is already valid as-is (no token needed), it just
     needs Coveralls enabled for this repo. -->
[![SonarCloud Quality](https://sonarcloud.io/api/project_badges/measure?project=BioDataUniMI_text2cypher-composer&metric=alert_status)](https://sonarcloud.io/dashboard?id=BioDataUniMI_text2cypher-composer)
[![Codacy Maintainability](https://app.codacy.com/project/badge/Grade/REPLACE_WITH_CODACY_BADGE_ID)](https://www.codacy.com/gh/BioDataUniMI/text2cypher-composer/dashboard)
[![Coveralls Coverage](https://coveralls.io/repos/github/BioDataUniMI/text2cypher-composer/badge.svg?branch=main)](https://coveralls.io/github/BioDataUniMI/text2cypher-composer?branch=main)

Translate a natural-language question into an executable Cypher query and run it
against a Neo4j database, using the prompting strategies from the [*bio2C*](https://github.com/BioDataUniMI/bio2C) benchmark: `vanilla`, `Schema`, `RAG`, `RAG+O`,
`Schema+RAG`, `Schema+RAG+O`.

## Install

```bash
pip install text2cypher-composer
```

Cloned this repo instead and want an editable install that picks up local changes?
`pip install -e .` from the repo root does that (see [CONTRIBUTING.md](CONTRIBUTING.md)).

Set `OPENAI_API_KEY` in the environment if using an OpenAI model id or the
`RAGDataset` embedder (both default to OpenAI embeddings/chat models).

Using a RAG-based technique (`"RAG"`, `"RAG+O"`, `"Schema+RAG"`, `"Schema+RAG+O"`, `adaptive_rag`,
or `RAGDataset` directly) needs `chromadb`, an optional extra — the base install works fine for
every non-RAG component (`"vanilla"`/`"Schema"`, `cascade_mode`, `rescue_prompt`,
`self_verification`, ...) without it:

```bash
pip install "text2cypher-composer[rag]"
```

Using an Anthropic model id (e.g. `"claude-sonnet-5"`) needs `ANTHROPIC_API_KEY` set, plus an extra:

```bash
pip install "text2cypher-composer[anthropic]"
```

Using a Google Gemini model id (e.g. `"gemini-2.5-flash"`) needs `GOOGLE_API_KEY` set, plus an extra:

```bash
pip install "text2cypher-composer[google]"
```

Using a DeepSeek model id (e.g. `"deepseek-chat"`) needs `DEEPSEEK_API_KEY` set, plus an extra:

```bash
pip install "text2cypher-composer[deepseek]"
```

LoRA-finetuning a local model (`finetune_lora`/`load_finetuned_model`) needs an extra:

```bash
pip install "text2cypher-composer[finetune]"
```

Embedding a RAG dataset with a local HuggingFace/sentence-transformers model instead of OpenAI
(`RAGDataset.index_from_root(..., embedding_model="sentence-transformers/...")`) needs another:

```bash
pip install "text2cypher-composer[local-embeddings]"
```

Using `schema_mode="ie_extraction"` with the ready-made `schemalink_ie_engine()` (instead of
bringing your own `ie_engine`) needs an extra too, plus an OpenAI API key configured for it
(`schemalink api-key set sk-...`):

```bash
pip install "text2cypher-composer[schemalink]"
```

Using the [web app](#web-app) needs an extra (Node.js is not required):

```bash
pip install "text2cypher-composer[webapp]"
```

## Usage

```python
from text2cypher_composer import run, RAGDataset

result = run(
    input_NL="How many miRNAs have the keyword 'precursor' in the label and a sequence size under 100 nucleotides?",
    model="gpt-4o",
    database={
        "uri": "neo4j+s://<host>:7687",
        "username": "<user>",
        "password": "<password>",
        "database": "<database>",
    },
    technique="vanilla",
)

print(result.cypher)
print(result.prompt)                    # exact messages sent to the model, fully instantiated
print(result.executed, result.result)   # result.result is None if execution failed
print(result.validation)                # CyVer report, always populated
print(result.execution_error)           # native Neo4j error (code + message), or None
print(result.execution_warnings)        # Neo4j notifications observed during execution, always populated
print(result.prompt_tokens)             # prompt's tiktoken token count, or None if tiktoken isn't installed
```

`show(result)` — also exported — is a ready-made pretty-printer instead of printing individual
fields yourself: the generated Cypher, its result rows, the always-populated CyVer validation
report, and (when present) rescue/`cascade_mode`/`adaptive_rag`/`self_verification` details. Pass
`show(result, show_prompt=True)` to also print the exact fully-instantiated prompt(s) sent to the
model.

### Techniques

| `technique`        | Uses schema | Uses `dataset` (RAG) |
|---------------------|:-----------:|:---------------------:|
| `"vanilla"`          |             |                        |
| `"Schema"`           |     ✓       |                        |
| `"RAG"`              |             |          ✓             |
| `"RAG+O"`            |             |          ✓             |
| `"Schema+RAG"`       |     ✓       |          ✓             |
| `"Schema+RAG+O"`     |     ✓       |          ✓             |

`"+O"` techniques additionally include the Neo4j output of each retrieved
example in the prompt. `dataset` must be provided if and only if `technique`
uses RAG.

### `schema_mode` (schema techniques only)

For `"Schema"`/`"Schema+RAG"`/`"Schema+RAG+O"`, `schema_mode` controls *how*
the schema is derived before being placed in the prompt — ported from the
miRNAKG schema-representation notebook ("The Impact of Schema Representation
in the Text2Cypher Task", https://doi.org/10.48550/arXiv.2505.05118), plus a
new LLM-driven pruning mode:

| `schema_mode`        | What it does                                                                 | Needs         |
|-----------------------|-------------------------------------------------------------------------------|---------------|
| `"schema"` (default)  | The plain schema as returned by Neo4j, no per-property stats.                 | —             |
| `"enhanced"`           | Adds per-property examples/min-max stats.                                     | —             |
| `"exact_match"`        | Prunes the enhanced schema to node labels mentioned (substring match) in the question, plus relationships between two mentioned labels. Falls back to the full schema if nothing matches. | — |
| `"ner_exact_match"`    | Same as `"exact_match"`, but named entities in the question are first masked with their entity type, so entity *values* (e.g. a gene name) don't get confused with schema field names. | `nlp` |
| `"similarity"`         | Prunes the base schema to labels/types/properties whose word-vector similarity to the question clears `similarity_threshold`. No fallback — an unrelated question can prune to nothing. | `nlp` |
| `"llm_pruning"`        | Asks `model` itself (via structured/JSON-schema output) which labels and relationship types are relevant. Falls back to the full schema if it selects none (and silently drops any hallucinated label/type not actually in the schema). | — |
| `"ie_extraction"`      | Runs schema-grounded information extraction (NER + relation extraction) over the question via a user-supplied `ie_engine`, and keeps exactly the entity types/relationship types/properties it found — no substring matching, unlike `"exact_match"`/`"ner_exact_match"`. | `ie_engine` |

`nlp` is a loaded NLP pipeline you bring yourself — this library never
imports spaCy (or any NLP library) directly, it only calls `nlp(text)` /
`nlp.vocab[...]` / token `.similarity()` on whatever you pass in, the same
"bring your own object" pattern `model` uses for non-OpenAI chat models:

```python
import spacy

# "ner_exact_match" needs named-entity recognition — a biomedical model, e.g.:
nlp = spacy.load("en_ner_bionlp13cg_md")

# "similarity" needs word vectors instead, e.g.:
nlp = spacy.load("en_core_web_md")

result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="Schema",
    schema_mode="ner_exact_match",
    nlp=nlp,
)
```

`schema_mode`/`nlp`/`similarity_threshold`/`ie_engine` are disallowed for
techniques that don't use the schema (`"vanilla"`, `"RAG"`, `"RAG+O"`) —
`run()` raises `ValueError` if you pass them there. The available modes are
listed by `list_schema_modes()`, and the individual pruning functions
(`exact_match_prune`, `ner_exact_match_prune`, `similarity_prune`,
`similarity_prune_nodes_only`, `llm_prune`, `llm_prune_nodes_only`,
`ie_prune`, `mask_entities`, `structured_schema_to_linkml`) are exported
standalone too, for pruning a schema outside of a full `run()` call — see
`cascade_mode` below for the nodes-only variants' purpose.

### `schema_components` (`"exact_match"`/`"ner_exact_match"`/`"ie_extraction"` only)

By default, these three modes only match/extract **entity types** (node
labels) against the question — exactly as before. `schema_components` widens
that to any combination of the four schema element kinds in `SchemaComponent`:

```python
from text2cypher_composer import SchemaComponent, list_schema_components

list_schema_components()
# ["entity_types", "relationship_types", "node_properties", "relationship_properties"]
```

- `"entity_types"` (default): node labels mentioned in the question.
- `"relationship_types"`: relationship types mentioned in the question — for
  `"exact_match"`/`"ner_exact_match"`, this additionally keeps a relationship
  whose *type* (not just its endpoints) is mentioned, instead of only
  inferring kept relationships from which node labels were selected.
- `"node_properties"` / `"relationship_properties"`: narrows a selected
  label's/type's properties down to the ones actually mentioned, instead of
  keeping every property of a selected label/type (the default). A label/type
  with no property mentioned keeps all of its properties rather than none —
  same "don't over-prune" fallback `exact_match_prune` already uses when no
  label at all is mentioned.

Entity types always anchor the selection for `"exact_match"`/
`"ner_exact_match"` (their matches decide which node types — and, via shared
endpoints, which relationships — survive); the other components only narrow
further what's kept once a label is selected. For `"ie_extraction"`,
`schema_components` instead controls what's *asked of* the extraction engine
in the first place (see below).

```python
result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="Schema",
    schema_mode="exact_match",
    schema_components=["entity_types", "relationship_types", "node_properties", "relationship_properties"],
)
```

### `ie_engine` (`"ie_extraction"` only)

`"ie_extraction"` asks a schema-grounded information-extraction engine —
rather than a substring-match heuristic — which entities, relations, and
(if requested via `schema_components`) attributes are present in the
question, then keeps exactly those. `structured_schema_to_linkml` first
converts the graph's structured schema into a
[LinkML](https://linkml.io/) YAML schema (no ontology grounding — just
classes/attributes named *exactly* like the Neo4j labels/types/properties,
since `ie_prune` only needs entity/relation/attribute presence, not links to
external ontology IDs); `ie_engine` is then called as
`ie_engine(schema_yaml, question)` and must return a dict shaped like
[SchemaLink](https://github.com/BioDataUniMI/schemalink-engine)'s output —
`{class_name: {"mentions": [{...}, ...]}}`, one entry per class actually
asked for (empty/absent `"mentions"` for a class found nowhere in the text):

```python
result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="Schema",
    schema_mode="ie_extraction",
    schema_components=["entity_types", "relationship_types"],
    ie_engine=my_ie_engine,  # callable: (schema_yaml, question) -> dict
)
```

**`schemalink_ie_engine()` is a ready-made `ie_engine`** backed by the real
[SchemaLink](https://github.com/BioDataUniMI/schemalink-engine) package —
`pip install schemalink-engine` (or
`pip install "text2cypher-composer[schemalink]"`), then set an OpenAI API key
for it (`schemalink api-key set sk-...`):

```python
from text2cypher_composer import schemalink_ie_engine

result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="Schema",
    schema_mode="ie_extraction",
    schema_components=["entity_types", "relationship_types"],
    ie_engine=schemalink_ie_engine(),
)
```

It bridges `ie_prune`'s `ie_engine(schema_yaml, question) -> dict` contract to
`schemalink_engine.pipeline.run_extraction_pipeline`, which works over
schema/text *file paths* and writes its output to a JSON file rather than
returning it — the adapter writes both to a scratch temp directory (so it
doesn't litter your cwd with the pipeline's `generated/`/`output/` working
directories) and reads the output back, unwrapping the `schemaResponse` key
the real pipeline nests each class's payload under (`{class_name:
{"schemaResponse": {"mentions": [...]}}}`) into the flat `{class_name:
{"mentions": [...]}}` shape `ie_prune` expects — without this, every class
looks mention-free and `ie_prune` silently falls back to the (near-)full
schema. It isn't thread-safe (the pipeline `chdir`s into that scratch
directory for the extraction's duration), so don't call it from multiple
threads concurrently.

`schemalink_ie_engine(include_node_types=True, include_relationship_types=True,
include_properties=True, with_dependencies=True, ground_entities=None)` — the
three booleans mirror `schema_components`'s entity/relationship/property split,
but coarser (node/relationship properties aren't split) and independent of
it: they filter the LinkML schema actually sent to SchemaLink on this call,
on top of whatever `schema_components` already restricted it to upstream —
e.g. `include_properties=False` still asks which entities/relationships are
mentioned, just not to also extract their property values. `with_dependencies`
toggles SchemaLink's dependency-aware extraction (each class's GPT call
conditioned on its dependencies' results — the default, and SchemaLink's own
default) vs. flat/independent extraction per class. `ground_entities` (e.g.
`{"mode": "auto"}`) grounds extracted entities to biomedical ontology IDs via
OAK — only for classes whose LinkML definition declares `annotators:`, and
downloads ontology databases on first use.

### `cascade_mode` / `skip_narrow_schema_filter` (pruning `schema_mode`s only)

Schema pruning can over-prune: too little schema in the prompt, and the model can't write a
correct query at all. `cascade_mode=True` (default `False`) retries the *whole* generation —
a fresh prompt, not `rescue_prompt`'s error-aware fix-up — with progressively less aggressive
pruning whenever an attempt fails to execute or comes back empty, stopping early once one
succeeds:

1. **`"narrow"`**: node labels, relationship types, *and* properties all narrowed to the question
   — `ALL_SCHEMA_COMPONENTS` for `"exact_match"`/`"ner_exact_match"`/`"ie_extraction"`; each
   mode's normal (most aggressive) pruning for `"similarity"`/`"llm_pruning"`. Skipped entirely
   if `skip_narrow_schema_filter=True`.
2. **`"nodes_only"`**: only node labels are matched — `DEFAULT_SCHEMA_COMPONENTS` for
   `"exact_match"`/`"ner_exact_match"`/`"ie_extraction"`; the new `similarity_prune_nodes_only`/
   `llm_prune_nodes_only` for `"similarity"`/`"llm_pruning"`. Relationships are kept when both
   endpoints are among the selected labels, and every property of a selected label/type is kept.
3. **`"full"`**: the unpruned schema — the final fallback, always tried last.

```python
result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="Schema",
    schema_mode="exact_match",
    cascade_mode=True,
    # skip_narrow_schema_filter=True,  # start straight at "nodes_only" instead of "narrow"
)

print(result.cascade_mode_level)          # "narrow" / "nodes_only" / "full" — which one was used
print(result.cascade_mode_attempts)       # how many levels were tried (1..3)
print(result.cascade_mode_prompts)        # the fully-instantiated prompt tried at each level
print(result.cascade_mode_prompt_tokens)  # their token counts, parallel to cascade_mode_prompts
```

`result.cypher`/`result.executed`/`result.result`/`result.validation`/`result.schema`/
`result.prompt` always reflect the level that was ultimately returned (the first one that
succeeded, or `"full"` if none did) — same as `rescue_prompt`'s existing "reflects the final
attempt" convention.

**`cascade_mode` and `rescue_prompt`/`max_retries` are mutually exclusive** — two different retry
strategies for the same problem (a failing/empty query), not meant to be stacked. `run()` raises
`ValueError` if `cascade_mode=True` is combined with `rescue_prompt=True` or a non-default
`max_retries`; pick one.

Only meaningful for a pruning `schema_mode` (`"exact_match"`, `"ner_exact_match"`, `"similarity"`,
`"llm_pruning"`, `"ie_extraction"`) — `"schema"`/`"enhanced"` have nothing to prune from, and
`run()` raises `ValueError` if combined with `cascade_mode=True`, same as it does for
`skip_narrow_schema_filter=True` without `cascade_mode=True`, or `cascade_mode=True` with
`dry_run=True` (there's nothing generated yet to fail/fall back from).

#### `cascade_strategy` — Incremental delta cascade

The cascade above repeats itself: `"narrow"`'s node labels/relationship types show up again,
folded into `"nodes_only"`'s bigger blob, which shows up again inside `"full"`'s — so a schema
element already sent to the model in an earlier, failed rung gets paid for again in every later
rung's prompt. `cascade_strategy="delta"` (default `"standard"`) avoids that redundancy without
falling into the opposite trap of showing a later rung *only* the new elements and nothing else —
each rung is still a fresh, self-contained prompt with no conversation history, so a bare delta
would leave the model unable to reference a label/type it saw only at an earlier rung. Two changes
on top of `"standard"`:

1. **`"narrow"`** — replaced by **`"true_narrow_top2"`**: instead of the mode's own narrow
   pruning (which can itself already be too wide — e.g. every relationship between two mentioned
   labels), it's built from `"nodes_only"`'s own node-label selection — same labels, every
   property, every inter-label relationship — with one extra trim: when a node-label pair is
   connected by more than 2 relationship types, only the 2 most lexically similar to the question
   survive (`narrow_top2_relationships`, purely token-overlap based, no `nlp`/`llm` needed). This
   makes `"true_narrow_top2"` a strict, cheap-to-fall-back-from *subset* of `"nodes_only"` — same
   labels/properties, fewer relationship choices — instead of a separately-selected schema that
   might already be as wide.
2. **`"nodes_only"`/`"full"`** — same selection as `"standard"`, but each one's prompt now carries
   a **compact inventory** of everything a previous rung already showed (label/type/property
   names only, via the terse non-enhanced `format_schema` style — no examples/statistics) plus
   only the schema elements *newly introduced* at this rung (`schema_delta`) shown in full. The
   "already shown" side accumulates across *all* previous rungs, not just the immediately
   preceding one, so the `"full"` rung's inventory covers both `"narrow"` and `"nodes_only"`.

Every rung, at every step of the cascade, is still a **fresh, independent, self-contained
prompt** — exactly like `cascade_strategy="standard"`, and deliberately *not* like
`rescue_prompt`'s fix-up mechanic: a rung carries no reference to a previous rung's generated
query or why it failed, so the effect of progressively revealing more schema can be studied in
isolation from `rescue_prompt`'s error-aware correction.

```python
result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="Schema",
    schema_mode="exact_match",
    cascade_mode=True,
    cascade_strategy="delta",
)

print(result.cascade_mode_level)   # "narrow" (= true_narrow_top2) / "nodes_only" / "full"
print(result.schema)               # that rung's text: inventory + delta, not the cumulative schema
print(result.prompt)               # a fresh, self-contained prompt -- no previous-rung reference
```

**Requires `cascade_mode=True`** — `run()` raises `ValueError` if `cascade_strategy` is anything
other than `"standard"` without it.

### `adaptive_rag` (RAG-using techniques only)

RAG retrieval can under-supply context too: too few retrieved examples, and the model may never
see the pattern it needs to write a correct query. `adaptive_rag=True` (default `False`) is the
RAG-side sibling of `cascade_mode` above: it retries the *whole* generation — a fresh prompt, not
`rescue_prompt`'s error-aware fix-up — with progressively **more** retrieved examples whenever an
attempt fails to execute or comes back empty, stopping early once one rung succeeds:

1. **`"minimal"`**: the dataset's configured `n_results` (its default, `3`) — today's normal,
   non-adaptive retrieval count, so the first try is identical to a plain (non-adaptive) call.
2. **`"moderate"`**: `min(2 * n_results, collection.count())`.
3. **`"full"`**: `min(5 * n_results, collection.count())` — the largest of the three, always tried
   last, but still a real, bounded cap — never *every* example in the collection, which for a
   real dataset (hundreds/thousands of examples) would blow the prompt budget for no benefit.

This is safe/informative by construction, not just "bigger": Chroma's top-k nearest-neighbor
retrieval is deterministic and monotonic (top-3 is always a strict prefix of top-6, top-6 of
top-15, ...), so a later rung's larger `n_results` only ever *adds* new, still-relevant
(similarity-ranked) examples on top of an earlier rung's — never duplicates or reorders them.

```python
result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="RAG",
    dataset=dataset,
    adaptive_rag=True,
)

print(result.adaptive_rag_level)          # "minimal" / "moderate" / "full" — which one was used
print(result.adaptive_rag_attempts)       # how many levels were tried (1..3)
print(result.adaptive_rag_prompts)        # the fully-instantiated prompt tried at each level
print(result.adaptive_rag_prompt_tokens)  # their token counts, parallel to adaptive_rag_prompts
```

`result.cypher`/`result.executed`/`result.result`/`result.validation`/`result.retrieved_examples`/
`result.prompt` always reflect the level that was ultimately returned (the first one that
succeeded, or `"full"` if none did) — same as `cascade_mode`'s existing "reflects the final
attempt" convention.

**`adaptive_rag` and `cascade_mode`/`rescue_prompt`/`max_retries` are mutually exclusive** — three
different retry strategies for the same problem (a failing/empty query), not meant to be stacked.
`run()` raises `ValueError` if `adaptive_rag=True` is combined with any of those; pick one.

Only meaningful for a RAG-using `technique` (`"RAG"`, `"RAG+O"`, `"Schema+RAG"`,
`"Schema+RAG+O"`) — `run()` raises `ValueError` if combined with a technique that doesn't use RAG,
or with `dry_run=True` (there's nothing generated yet to fail/fall back from).

### `rag_judge` (RAG-using techniques only)

RAG retrieval ranks examples purely by embedding similarity between the input question and each
example's question. Two questions can look alike yet need very different Cypher, and a
less similar-looking example may share exactly the query pattern you need. `rag_judge=True` adds an
**LLM-as-a-judge** step between retrieval and prompt construction: one extra LLM call scores every
retrieved `(question, Cypher[, output])` pair from 0 to 10 and flags whether it is `useful` for the
input question, then the examples are **reranked** by that score and the unhelpful ones **dropped**.

```python
from text2cypher_composer import RAGDataset, run

result = run(
    input_NL="Which genes are associated with asthma?",
    model="gpt-4o",
    database=db,
    technique="RAG",
    dataset=RAGDataset.from_root("path/to/dataset"),
    rag_judge=True,
    rag_judge_model="gpt-4o-mini",
    rag_judge_n_retrieve=10,  # retrieve 10 examples from the vector store...
    rag_judge_max_keep=3,     # ...and keep the judge's best 3 in the prompt
)

for j in result.retrieved_examples["judgments"]:
    print(j["original_rank"], j["id"], j["relevance_score"], j["kept"], j["reasoning"])
```

The two numbers to choose are how many examples to retrieve and how many to keep:

| Case | What happens |
|---|---|
| `rag_judge_n_retrieve` > `rag_judge_max_keep` | the judge reorders the examples and the best `rag_judge_max_keep` go in the prompt |
| `rag_judge_n_retrieve` = `rag_judge_max_keep` | the judge only reorders them, nothing is dropped (its prompt says so) |
| `rag_judge_n_retrieve` < `rag_judge_max_keep` | `ValueError`, raised before the pipeline starts |

Options (all rejected with `ValueError` if `rag_judge` is False):

- `rag_judge_model`: the judge model (defaults to `model`).
- `rag_judge_rerank` (default `True`): order kept examples by score; if `False`, keep similarity order.
- `rag_judge_filter`: drop examples judged not useful. Default: `True`, unless `rag_judge_max_keep` is
  given, so that exactly that many examples are kept. Set it to `True` to also drop unhelpful ones.
- `rag_judge_min_score`: also drop examples scored below this threshold (0–10).
- `rag_judge_min_keep` (default `0`): never keep fewer than this many examples.
- `rag_judge_n_retrieve`: how many examples to retrieve (default: the dataset's `n_results`). Not
  available with `adaptive_rag`, which sizes its own rungs.
- `rag_judge_max_keep`: how many examples to keep, the best scored (default: no cap).
- `rag_judge_criteria`: free-text extra guidance for the judge.
- `rag_judge_method` (default `"json_schema"`): `"text"` lets the judge answer freely and end with a
  JSON object that is validated afterwards. Use it for models that judge worse under schema-constrained
  decoding: with gpt-oss on Ollama, constrained scores collapse to 0 even when the reasoning is right.

Works with `adaptive_rag` (each rung tried is judged) and with `dry_run` (the judge still runs, so
you can inspect the judged prompt). The underlying function, `judge_examples`, is exported for use
outside `run()`.

### `cache_schema` (schema techniques only)

Extracting a graph's schema from Neo4j isn't free: the base extraction alone is 3+ APOC-backed
queries, and the "enhanced" schema every pruning `schema_mode` uses (`"exact_match"`,
`"ner_exact_match"`, `"llm_pruning"`, `"ie_extraction"`) adds **one more query per node label and
per relationship type** on top of that. None of this changes across the many questions of a
benchmark run against the same database, so re-extracting it on every `run()` call — multiplied by
every `cascade_mode` rung — is pure overhead that dominates wall-clock time once you're testing
hundreds or thousands of questions.

`cache_schema=True` (the **default**) caches the extracted schema per `(database, is_enhanced,
sample)` and reuses it across every `run()` call made against the same graph instance — including
every rung of `cascade_mode`, which used to (incorrectly) re-extract the full schema a second time
for its `"full"` rung even within a single call; that's now fixed for free, cache or not. Only the
extraction step is cached — the per-question filtering/pruning (`exact_match_prune`, `llm_prune`,
`ie_prune`, ...) and every LLM call still happen for every question, so `cache_schema` cuts the
technical schema-extraction overhead, not model cost:

```python
# same `database` (a Neo4jGraph instance, or an equivalent dict) reused across every question —
# resolve it once yourself for the cache to actually kick in across the loop
from text2cypher_composer import resolve_database  # or build a Neo4jGraph directly

graph = resolve_database({})  # falls back to the NEO4J_* environment variables

for question in questions:  # e.g. 2500 rows of a benchmark
    result = run(
        input_NL=question,
        model="gpt-4o",
        database=graph,       # the same instance every time
        technique="Schema",
        schema_mode="exact_match",
        cascade_mode=True,
        # cache_schema=True is the default — nothing else to pass
    )
```

`evaluate_technique` (see "Bulk evaluation" below) already resolves `database` once and reuses it
for every question/attempt, so it benefits automatically; calling `run()` yourself in a loop only
benefits if you likewise resolve `database` into a single `Neo4jGraph` once and pass that same
instance every time — passing a dict on every call still reconnects and (without this) re-extracts
the schema every time.

Pass `cache_schema=False` if your schema genuinely changes mid-experiment (e.g. you're writing to
the graph between questions), or call `clear_schema_cache(graph)` — or `clear_schema_cache()` with
no argument to drop every graph's cached schema — to invalidate an already-cached entry instead of
disabling caching outright.

### `database`

Either a `langchain_community.graphs.Neo4jGraph` instance, or a dict with
`uri`/`username`/`password`/`database` keys (an empty dict `{}` falls back to
the `NEO4J_URI`/`NEO4J_USERNAME`/`NEO4J_PASSWORD`/`NEO4J_DATABASE` environment
variables).

### `model`

**The chat backend is pluggable via `model`.** It accepts these kinds of values:

- an **OpenAI** chat model id, e.g. `"gpt-4o"`, `"gpt-4o-mini"`, or a fine-tuned `"ft:..."` id
  — needs `OPENAI_API_KEY`. Reasoning models (`"gpt-5.5"`, `"o3"`, ...) work too, with the parameters
  they accept: no `stop` sequence, a higher token limit (it includes the hidden reasoning), and
  `temperature=0` only for gpt-5.1, 5.2 and 5.4. The others use their own default, so their answers can
  vary between runs. `-pro` and `-codex` models don't support the chat endpoint and can't be used;
- an **Anthropic** chat model id, e.g. `"claude-sonnet-5"`, `"claude-opus-4-1"` — a `"claude"`
  prefix is what selects this backend. Needs `ANTHROPIC_API_KEY` and the optional `anthropic`
  extra: `pip install "text2cypher-composer[anthropic]"`;
- a **Google Gemini** chat model id, e.g. `"gemini-2.5-pro"`, `"gemini-2.5-flash"` — a `"gemini"`
  prefix selects this backend. Needs `GOOGLE_API_KEY` and the optional `google` extra:
  `pip install "text2cypher-composer[google]"`;
- a **DeepSeek** chat model id, e.g. `"deepseek-chat"`, `"deepseek-reasoner"` — a `"deepseek"`
  prefix selects this backend. Needs `DEEPSEEK_API_KEY` and the optional `deepseek` extra:
  `pip install "text2cypher-composer[deepseek]"`;
- a model behind an **OpenAI-compatible endpoint** (Ollama, LM Studio, vLLM, llama.cpp, a gateway):
  build it with `load_endpoint_model`, see below;
- or any other LangChain-compatible chat model / `Runnable` — e.g. a `HuggingFacePipeline`
  wrapping a local checkpoint (Llama, Mistral, Qwen, ..., base or fine-tuned via PEFT — see
  "Fine-tuning your own model" below), or a chat model from any other provider you've already
  built yourself — pre-configured with its own generation parameters, the same "bring your own
  object" pattern `embedding_model`/`nlp` use elsewhere in this library.

None of these prefixes overlap (`"gpt-"`/`"o1"`/`"ft:..."` vs. `"claude-"` vs. `"gemini-"` vs.
`"deepseek-"`), so a plain model id string is always resolved unambiguously — see
`llm_backend_for` if you want the exact rule.

**Endpoints.** `load_endpoint_model` connects to any server that speaks OpenAI's API:

```python
from text2cypher_composer import load_endpoint_model

model = load_endpoint_model("llama3.1", "http://localhost:11434/v1")            # Ollama
model = load_endpoint_model("my-model", "https://host/v1", api_key="...", max_tokens=2048)

result = run(input_NL="...", model=model, database={}, technique="Schema")
```

Your `OPENAI_API_KEY` is never sent to these servers: pass `api_key` if they need one. Any `<think>`
block is removed from the answer. Structured output (`llm_pruning`, `self_verification`, the default
`rag_judge` method) works if both the server and the model support it.

**Local models: the prompt format is detected automatically.** `load_local_model` loads a Hugging
Face model and checks whether its tokenizer has a chat template (needs the `finetune` extra):

| Tokenizer | `prompt_format` | What happens |
|---|---|---|
| no chat template (e.g. Llama 3.1 8B base) | `"plain"` | plain-text prompt; only the first query is kept |
| chat template (e.g. Domyn Edge, Llama/Qwen Instruct) | `"chat"` | the model's chat format; any `<think>` block is removed |

```python
from text2cypher_composer import load_local_model

llama = load_local_model("meta-llama/Llama-3.1-8B")
llama.prompt_format  # "plain"

result = run(input_NL="...", model=llama, database={}, technique="Schema")

# Domyn Edge runs Python code downloaded from its repo, so you have to allow it yourself.
# Read that code first, and pin the commit you read:
domyn = load_local_model(
    "domyn/Domyn-Edge-Teacher-IF-delooped", trust_remote_code=True, revision="<commit>",
)
domyn.prompt_format  # "chat"
```

Only the tokenizer's files are read: no test question is sent to the model. Some base models ship
a chat template anyway (e.g. `Qwen/Qwen2.5-7B`): override the choice with `prompt_format="plain"`.
`adapter_path=` adds a LoRA adapter trained with the same prompt format (for `finetune_lora`
adapters use `load_finetuned_model`). If you load the model yourself, e.g. quantized, wrap it with
`LocalModel(model, tokenizer)`. Like `HuggingFacePipeline`, it only generates text, so features
that need structured output (`llm_pruning`, `self_verification`, the default `rag_judge` method)
need a different model.

### `rescue_prompt` / `max_retries`

`rescue_prompt=True` (default `False`) retries a query that fails to execute or comes back
empty with a second "fix this query" prompt — reusing the same schema/examples context as
`technique`, plus the bad query and an `error_message`. Ported from the miRNAKG rescue-prompt
notebook, and `error_message` concatenates every signal available about the failure, in order:

1. the **native Neo4j error** (code + message) if the query didn't execute at all;
2. an `"Empty result set."` note if it executed but returned nothing;
3. **CyVer's validation report** (`validation.syntax_metadata`/`schema_metadata`/
   `properties_metadata`, both its warning-level notifications and hard errors), which `run()`
   already computes for every query.

Raw Neo4j notifications (deprecated syntax, unknown labels/relationship-types/properties,
cartesian products, etc. — still captured separately on `result.execution_warnings`, see below)
are deliberately left out of `error_message` to save tokens: CyVer's schema/properties validators
already surface the notification codes that matter for a fix-up (unknown labels, relationship
types, property keys), so including both would just duplicate them in the prompt.

```python
result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="vanilla",
    rescue_prompt=True,
    max_retries=2,  # optional, defaults to 1
)

print(result.initial_cypher)              # what the model generated first
print(result.cypher)                      # the final (possibly rescued) query
print(result.rescued, result.rescue_attempts)
print(result.rescue_error_messages)       # the error_message fed to each rescue attempt, in order
print(result.rescue_prompts)              # the fully-instantiated messages sent for each rescue attempt
print(result.rescue_prompt_tokens)        # token count of each rescue prompt — a list of rescue_attempts numbers
```

Each rescue attempt stops early once one succeeds (executes and returns a non-empty result);
`max_retries` caps how many are tried before giving up — it must be `>= 1` (`run()` raises
`ValueError` for `max_retries=0` or negative). `result.cypher`/`result.executed`/`result.result`/
`result.validation`/`result.execution_error`/`result.execution_warnings` always reflect the
*final* attempt; `result.initial_cypher` and `result.prompt` (the exact messages sent) always
reflect the *first* one.

`result.rescue_error_messages` and `result.rescue_prompts` are parallel lists — one entry per
rescue attempt (`rescue_prompts[i]` is the exact messages sent for `rescue_error_messages[i]`),
both empty if `rescued` is `False` — so you can inspect exactly what each fix-up prompt was told
went wrong, and what it was actually sent.

`result.execution_error`/`result.execution_warnings` — the native Neo4j error (if it didn't
execute) and any Neo4j notifications observed during execution — are populated for the *final*
attempt regardless of whether `rescue_prompt` is used at all; they're the same signals
`rescue_error_messages` is built from (see below), just always available, not only when rescuing.

`result.prompt_tokens` (the initial prompt's `tiktoken` token count) and
`result.rescue_prompt_tokens` (the parallel per-attempt count for `rescue_prompts` — a list of
`rescue_attempts` numbers) let you tally exactly how many extra tokens `rescue_prompt` costs on
top of the initial generation. If `tiktoken` isn't installed
(`pip install "text2cypher-composer[dataset-tools]"`), each count is `None` instead of raising —
`rescue_prompt_tokens` is then a list of `None`s the same length as `rescue_attempts`, not an
empty list (it's only empty when `rescued` is `False`).

### `self_verification` (requires `rescue_prompt` or `cascade_mode`)

`rescue_prompt` and `cascade_mode` both decide whether to retry using purely mechanical checks:
did the query fail to execute, come back empty, or fail CyVer's syntax check (`rescue.
needs_rescue`)? None of that catches a query that runs cleanly, returns rows, and is
syntactically valid, yet still doesn't answer what was actually asked — the wrong direction on a
relationship, an aggregate over the wrong property, a filter that's subtly too broad/narrow, and
so on. `self_verification=True` (default `False`) adds a **post-execution semantic check**: once
an attempt looks mechanically fine, a model is asked to review the question, the generated
`cypher`, and the rows it returned, and judge whether it actually answers the question. Often the
same model that generated a query is able to catch its own mistake on a second look. A
mechanically-broken attempt is retried as before, without spending a verification call on it — the
semantic check only runs once mechanical checks already pass, and its verdict becomes the retry
decision instead:

```python
result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="vanilla",
    rescue_prompt=True,       # or cascade_mode=True instead
    self_verification=True,
    # verification_model="gpt-5",            # optional -- defaults to reusing `model`
    # verification_criteria="answer must include units",  # optional extra guidance
)

print(result.self_verification_passed)     # True/False, or None if never checked
print(result.self_verification_reasoning)  # the model's explanation either way
```

Under `rescue_prompt`, a failed semantic verdict's reasoning also flows into the fix-up prompt's
`error_message` (`rescue.build_error_message`'s `semantic_feedback`, appended as `"Semantic
review: ..."`), so the model is actually told *why* its technically-valid query is being rejected.
Under `cascade_mode`, a failed verdict at one rung falls through to the next exactly like a
mechanical failure would, with no error context — consistent with `cascade_mode`'s existing
"fresh prompt, not a fix-up" design.

`verification_model` picks which model judges the query (any `model`-compatible value); it
defaults to reusing the main generation `model` if omitted. `verification_criteria` is free-text
extra evaluation guidance appended to the verification prompt, on top of "does this query answer
the question".

**Requires `rescue_prompt=True` or `cascade_mode=True`** — `run()` raises `ValueError` otherwise,
since there would be no retry for a semantic verdict to inform; `verification_model`/
`verification_criteria` are likewise rejected if passed without `self_verification=True`. Costs
one extra LLM call per mechanically-valid attempt/rung, on top of whatever `rescue_prompt`/
`cascade_mode` already cost.

### `dry_run`

`dry_run=True` (default `False`) builds and returns the fully-instantiated `prompt` — schema
resolved, RAG examples retrieved, exactly as it would be for a real call — but stops there: no
generation call, no Cypher execution, no CyVer validation, no rescue. `cypher`/`initial_cypher`/
`result`/`validation` are all `None`, and `executed` is `False`:

```python
preview = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="Schema+RAG",
    dataset=dataset,
    dry_run=True,
)

print(preview.prompt)         # the exact messages that *would* be sent to the model
print(preview.prompt_tokens)  # their tiktoken token count — still computed, no API call needed
print(preview.cypher)         # None — nothing was generated
```

Useful to sanity-check what a given `technique`/`schema_mode`/`dataset` combination would
actually send the model — including its token count, so `dry_run=True` alone is enough to compare
how many tokens different `schema_mode`s cost — without spending an API call (or a database
write, for techniques that execute) on it. Incompatible with `rescue_prompt=True` — `run()`
raises `ValueError` if both are passed, since `dry_run` generates nothing to rescue.

### `dataset` (RAG techniques only)

A `RAGDataset` pointing at a persisted Chroma collection of embedded NL
questions, plus the sibling `CypherQueries/` (and `Neo4jOutputs/` for `+O`
techniques) directories holding the corresponding golden Cypher/output for
each embedded question — mirroring the layout under
[`bio2C/evaluating_text2cypher`](bio2C/evaluating_text2cypher):

```python
from text2cypher_composer import RAGDataset

dataset = RAGDataset.from_root("bio2C/evaluating_text2cypher")
# equivalent to:
# RAGDataset(
#     chroma_path="bio2C/evaluating_text2cypher/chroma_db",
#     cypher_dir="bio2C/evaluating_text2cypher/CypherQueries",
#     output_dir="bio2C/evaluating_text2cypher/Neo4jOutputs",
# )

result = run(
    input_NL="...",
    model="gpt-4o",
    database={},  # uses NEO4J_* env vars
    technique="Schema+RAG+O",
    dataset=dataset,
)
```

A plain path string is also accepted for `dataset` and is resolved via
`RAGDataset.from_root`.

### Building your own RAG dataset

`build_rag_example_files` materializes the `NLquestions/`, `CypherQueries/`, and
`Neo4jOutputs/` directories a `RAGDataset` expects, from your own examples —
useful when you don't already have a *bio2C*-style benchmark on disk:

```python
import pandas as pd
from text2cypher_composer import build_rag_example_files, RAGDataset

df = pd.DataFrame([
    {"question": "How many genes are there?", "cypher": "MATCH (g:Gene) RETURN count(g) AS c"},
    {"question": "List all cancers.", "cypher": "MATCH (c:Cancer) RETURN c.Label AS Cancer"},
])

files = build_rag_example_files(
    df,
    name="my_examples",   # subfolder name, e.g. mirrors bio2C's "1hop"/"3hop"/...
    database={},           # uses NEO4J_* env vars; each query is executed to capture its output
    root="my_dataset",     # NLquestions/CypherQueries/Neo4jOutputs are created under here
)
```

Each row becomes a `question_i.txt`/`cypher_i.txt` pair (1-indexed), plus an
`output_i.txt` obtained by running the query against `database` (a `LIMIT` is
appended if the query doesn't already have one; long string values are
truncated to keep files compact). Call it multiple times with different
`name`s to build up several example groups under the same `root`.

This does **not** build the Chroma index itself. `RAGDataset.index_from_root`
does that: it embeds every file under `root/NLquestions/` and stores them in a
Chroma collection at `root/chroma_db`, then returns a ready-to-use
`RAGDataset`:

```python
dataset = RAGDataset.index_from_root(
    "my_dataset",
    embedding_model="text-embedding-3-large",  # the default — see below for alternatives
)

result = run(
    input_NL="...",
    model="gpt-4o",
    database={},
    technique="RAG",
    dataset=dataset,
)
```

**The embedding backend is pluggable via `embedding_model`.** It accepts three kinds of values:

- an **OpenAI** embedding model id, e.g. `"text-embedding-3-large"` (the default),
  `"text-embedding-3-small"` — needs `OPENAI_API_KEY`;
- a **HuggingFace/sentence-transformers** model id, e.g.
  `"sentence-transformers/all-mpnet-base-v2"` — runs locally, no API key or network calls
  needed at retrieval time. A `"/"` in the string is what selects this backend (that's how
  HuggingFace ids are conventionally shaped; OpenAI's never contain one). Needs the optional
  `local-embeddings` extra: `pip install "text2cypher-composer[local-embeddings]"`;
- or an already-built LangChain `Embeddings` instance, for any other backend — the same "bring
  your own object" pattern `model`/`nlp` use elsewhere in this library.

```python
dataset = RAGDataset.index_from_root(
    "my_dataset",
    embedding_model="sentence-transformers/all-mpnet-base-v2",
)
```

**You never have to pass `embedding_model` again after indexing.** Whichever one was used is
recorded alongside the Chroma collection (a small `<collection_name>.embedding.json` file next
to it under `root/chroma_db/`), so every later call — `index_from_root` reusing the collection,
or a plain `RAGDataset.from_root("my_dataset")` used directly for retrieval — automatically picks
it back up:

```python
dataset = RAGDataset.from_root("my_dataset")   # embedding_model omitted...
result = run(..., technique="RAG", dataset=dataset)  # ...retrieval still uses the model it was indexed with

dataset.recorded_embedding()
# EmbeddingMeta(backend='huggingface', model='sentence-transformers/all-mpnet-base-v2')
```

If you *do* pass an `embedding_model` that doesn't match what a collection was actually indexed
with, `run()`/`index_from_root()`/`retrieve_examples()` raise `ValueError` instead of silently
retrieving garbage — a query embedded with a different model than its documents produces
meaningless similarity scores. Similarly, if a collection was indexed with an OpenAI model and
`OPENAI_API_KEY` isn't set when retrieval is attempted (e.g. a later session where the key was
never exported), a clear `ValueError` is raised rather than a cryptic OpenAI auth error — an
already-built `Embeddings` instance can't be reconstructed from what's recorded either, so it
must be passed again explicitly (recorded as backend `"custom"`).

**It doesn't re-embed from scratch every time either.** If a collection
already exists at `root/chroma_db`, `index_from_root` loads and reuses it as-is
by default — no API calls — so calling it again later (a new session, a
restarted notebook, ...) just loads what's already there. Pass `rebuild=True`
only when you actually want to re-embed, e.g. after adding new examples under
`root/NLquestions/`:

```python
dataset = RAGDataset.index_from_root("my_dataset")               # loads existing, instant
dataset = RAGDataset.index_from_root("my_dataset", rebuild=True) # re-embeds from scratch
```

### Fine-tuning your own model

Two paths to a model specialized on your own question/Cypher examples, ported from
[`bio2C/evaluating_text2cypher/evaluating_text2cypher_gpt.ipynb`](bio2C/evaluating_text2cypher/evaluating_text2cypher_gpt.ipynb)
(dataset preparation) and
[`bio2C/finetuning_LLaMa3-8B/Finetuning_llama3-8b.ipynb`](bio2C/finetuning_LLaMa3-8B/Finetuning_llama3-8b.ipynb)
(LoRA training) — both start from the same leveled gold dataset.

#### Reproducibility of the train/test split

The split-generation code is included in
[`text2cypher_composer/finetune_dataset.py`](text2cypher_composer/finetune_dataset.py),
in `split_finetune_dataset`. It samples the test set independently within each
dataset level and uses the remaining rows for training. The split used in the
experiments is therefore reproduced with:

```python
train_df, test_df = split_finetune_dataset(
    df, test_frac=0.10, random_state=42
)
```

**1. Prepare the dataset.** `load_finetune_levels` loads and concatenates *bio2C*-style leveled
gold JSON files (`nodeLevel.json`, `1hop.json`, ...; each a list of `{"question", "cypher"}`
records), tagging every row with its source `level` and a *bio2C*-style `ID`:

```python
from text2cypher_composer import load_finetune_levels, max_cypher_tokens, split_finetune_dataset

df = load_finetune_levels({
    "nodeLevel": "FTdataset/nodeLevel.json",
    "1hop": "FTdataset/1hop.json",
    "2hop": "FTdataset/2hop.json",
})

max_cypher_tokens(df)  # {'longest_cypher': ..., 'n_tokens': ..., 'max_tokens': ...} — needs `tiktoken`

train_df, test_df = split_finetune_dataset(df, test_frac=0.10, random_state=42)
```

**2. Export it.** `write_local_finetune_dataset` writes the format `finetune_lora` reads back in;
`build_gpt_finetune_jsonl` writes a chat-format `.jsonl`, one `{"messages": [...]}` line per example
with an optional system message, for hosted fine-tuning services that take OpenAI's format:

```python
from text2cypher_composer import write_local_finetune_dataset, build_gpt_finetune_jsonl

write_local_finetune_dataset(train_df, "FTdataset_local.json")
build_gpt_finetune_jsonl(train_df, "FTdataset_GPTviaGUI.jsonl")
```

**OpenAI's own fine-tuning has [closed](https://developers.openai.com/api/docs/deprecations)**: since
15 December 2026 no new jobs can be created. Existing `ft:...` models still work with
`run(model="ft:...")` until their base model is shut down: 14 January 2027 for those based on GPT-4o,
GPT-4o mini, GPT-4.1 and GPT-4.1 mini.

**3. Or LoRA-finetune a local model yourself**, e.g. LLaMA — `finetune_lora` needs the optional
`finetune` extra (`pip install "text2cypher-composer[finetune]"`: torch, transformers, peft,
datasets) and, realistically, a GPU. The default base model, `meta-llama/Llama-3.1-8B`, is
**gated** on Hugging Face: accept its license on the model page and run `huggingface-cli login`
(or set `HF_TOKEN`) before calling `finetune_lora`/`load_finetuned_model`, otherwise you'll hit a
401/403:

```python
from text2cypher_composer import LoRATrainingConfig, finetune_lora, load_finetuned_model

result = finetune_lora(
    train_df,  # "question"/"cypher" columns
    config=LoRATrainingConfig(output_dir="./llama3_lora_mirnakgt2c"),
)

# Load the adapter back as a ready-to-use Runnable:
llama_ft = load_finetuned_model("meta-llama/Llama-3.1-8B", result.adapter_path)

result = run(
    input_NL="...",
    model=llama_ft,      # <-- an already-built Runnable, instead of a string
    database={},
    technique="vanilla",
)
```

`LoRATrainingConfig` defaults match the notebook (4-bit-quantized `meta-llama/Llama-3.1-8B`,
LoRA rank 16 on the attention/MLP projections, 3 epochs) — override any field to change them.
`finetune_lora(..., callbacks=[...])` takes `transformers.TrainerCallback`s, to follow a training's
progress.
`load_finetuned_model` (or a `HuggingFacePipeline` you build yourself, fine-tuned or not) works
the same "bring your own `Runnable`" way `model` already supports for any non-OpenAI chat model.

**`base_model` isn't limited to Llama.** `DEFAULT_TARGET_MODULES` (the LoRA adapter's
attention/MLP projection names) applies unchanged to any Llama-style architecture, which also
covers Mistral and Qwen2 checkpoints — just override `base_model` (and `output_dir`, so adapters
don't collide):

```python
result = finetune_lora(
    train_df,
    config=LoRATrainingConfig(
        base_model="Qwen/Qwen2.5-7B-Instruct",  # or "mistralai/Mistral-7B-Instruct-v0.3"
        output_dir="./qwen2.5_lora_mirnakgt2c",
    ),
)

qwen_ft = load_finetuned_model("Qwen/Qwen2.5-7B-Instruct", result.adapter_path)
```

Unlike `meta-llama/Llama-3.1-8B`, most Mistral/Qwen repos aren't gated — but that varies by
repo, so check the model page for whichever one you pick.

The scripts for the Llama-3.1-8B fine-tuning on twt2C, fin2C and bio2C (BF16, no quantization) are
in [`scripts/llama_finetuning/`](scripts/llama_finetuning/).

### Introspection

A few helpers that need no database/model/dataset — useful for building a UI
around `run()`, or for validating a `technique` string upfront:

```python
from text2cypher_composer import (
    list_techniques, describe_technique, list_technique_info,
    get_prompt_template, get_all_prompt_templates,
)

list_techniques()
# ['vanilla', 'Schema', 'RAG', 'RAG+O', 'Schema+RAG', 'Schema+RAG+O']

describe_technique("Schema+RAG+O")
# TechniqueInfo(technique='Schema+RAG+O', uses_schema=True, uses_rag=True, uses_output=True)

list_technique_info()  # describe_technique() for every technique

get_prompt_template("Schema+RAG")
# [{'role': 'system', 'content': '...'}, {'role': 'human', 'content': '...{enhanced_schema}...{examples}...{question}...'}]

get_all_prompt_templates()  # get_prompt_template() for every technique, keyed by technique value
```

`get_prompt_template`/`get_all_prompt_templates` return the **parametric**
prompt (placeholders left as literal text, e.g. `{question}`) — for the
fully-instantiated prompt actually sent to the model on a given call, use
`Text2CypherResult.prompt` (returned by `run()`).

### Bulk evaluation

`evaluate_technique` runs `technique` over a whole gold test set and reports
Jaro-Winkler, normalized Levenshtein, Jaccard, Coverage, and pass@k:

```python
import pandas as pd
from text2cypher_composer import evaluate_technique

gold_df = pd.DataFrame([
    {"question": "How many genes are there?", "cypher": "MATCH (g:Gene) RETURN count(g) AS c"},
    {"question": "List all cancers.", "cypher": "MATCH (c:Cancer) RETURN c.Label AS Cancer"},
])

report = evaluate_technique(
    gold_df,
    model="gpt-4o",
    database={},          # uses NEO4J_* env vars
    technique="Schema",
    k=3,                   # optional, defaults to 1
    rescue_prompt=True,    # optional, defaults to False — see `run()`'s rescue_prompt
    max_retries=2,         # optional, defaults to 1
)

print(report.summary)
# EvaluationSummary(technique='Schema', model='gpt-4o', n_questions=2, k=3,
#                    mean_jaro_winkler=..., mean_levenshtein=..., mean_jaccard=...,
#                    mean_coverage=..., pass_at_k={1: ..., 2: ..., 3: ...})

report.to_dataframe()  # one row per question, with a pass@1/pass@2/pass@3 column each
```

To bulk-evaluate schema filtering and `cascade_mode`/`adaptive_rag` — not just `technique` — pass the
same arguments `run()` takes; `evaluate_technique` forwards them to every attempt:

```python
report = evaluate_technique(
    gold_df,
    model="gpt-4o",
    database={},
    technique="Schema",
    schema_mode="exact_match",       # any pruning schema_mode `run()` accepts
    cascade_mode=True,
    cascade_strategy="delta",        # the "Incremental delta cascade" — see `cascade_strategy` above
)

report.to_dataframe()["cascade_mode_level"]  # which rung ("narrow"/"nodes_only"/"full") each question resolved at
```

For each question, `k` independent Cypher completions are generated (via
`run()`, so every attempt goes through the full technique pipeline —
schema/RAG retrieval, execution, CyVer validation) and compared against the
gold query's actual result rows (obtained by executing `row["cypher"]`
against `database`). `jaro_winkler`/`levenshtein`/`jaccard`/`coverage` are
computed on the first attempt; `pass@j` (for every `j` in `1..k`) is whether
at least one of the first `j` attempts exactly reproduced the gold result
(`coverage == 1.0`). `k` defaults to `1` (only `pass@1` is reported); raise
it to also get `pass@2`, ..., `pass@k`.

`jaro_winkler_similarity`, `normalized_levenshtein_similarity`,
`jaccard_similarity`, and `coverage_similarity` are exported standalone too,
for scoring a single (gold, predicted) pair without a full bulk run. Jaccard
and Coverage compare two queries' *result rows* rather than their Cypher
text: since Neo4j doesn't guarantee row order without `ORDER BY`, rows are
greedily bipartite-matched by similarity before being compared whenever the
gold query has none.

`evaluate_technique` also forwards, to every attempt, every schema-filtering and retry-strategy
argument `run()` takes — same names, same defaults:

- `schema_mode`/`schema_components`/`nlp`/`similarity_threshold`/`ie_engine` — how the schema is
  derived/pruned for a schema-using `technique` (see `schema_mode` above). This is what lets a
  bulk evaluation actually exercise schema filtering — passing none of these evaluates with the
  plain, unpruned schema (`run()`'s own default), same as before this was added.
- `rescue_prompt`/`max_retries` (default `False`/`1`), `cache_schema` (default `True`), and
  `self_verification`/`verification_model`/`verification_criteria` (default `False`/`None`/`None`,
  requires `rescue_prompt=True`).
- `rag_judge` and every `rag_judge_*` option (see `rag_judge` above).
- `cascade_mode`/`skip_narrow_schema_filter`/`cascade_strategy` (default `False`/`False`/
  `"standard"`) and `adaptive_rag` (default `False`) — the two retry-from-scratch strategies (see
  `cascade_mode` and `adaptive_rag` above); mutually exclusive with each other and with
  `rescue_prompt`, same as `run()` enforces.

**Check the ground truth too.** When a gold query fails or returns no rows, a generated query that also
fails or returns nothing scores 1.0. The `gold_error` column holds the error of a gold query that
failed (`None` otherwise), and `gold_data` its rows.

`on_question=` takes a function called with each question's evaluation as soon as it's ready, to show
progress or keep partial results; `summarize_evaluations(details, technique, model, k)` computes the
summary of any list of them.

Besides the metric/pass@j columns, `report.to_dataframe()` also carries, per question: any
columns `gold_df` had beyond `question`/`cypher` (e.g. *bio2C*'s `"ID"`/`"level"`, if you built
`gold_df` with `load_finetune_levels`), `prompt`/`prompt_tokens` (the exact messages sent for the
first attempt and their `tiktoken` token count — `None` if `tiktoken` isn't installed; compare it
across `technique`/`schema_mode` rows to see how many tokens schema filtering saves),
`gold_data`/`predicted_data` (the gold/generated query's result rows), `execution_error`/
`execution_warnings` (the native Neo4j error/notifications from the first attempt's actual
execution, populated regardless of `rescue_prompt`), `rescued`/`rescue_attempts` (whether — and
how many retries — the first attempt needed to stop failing/coming back empty, when
`rescue_prompt=True`; `False`/`0` otherwise), `rescue_error_messages`/`rescue_prompts` (the
`error_message`/fully-instantiated messages sent for each retry), `rescue_prompt_tokens`
(their token counts, to tally how many extra tokens `rescue_prompt` costs across the whole gold
set), `self_verification_passed`/`self_verification_reasoning` (the first attempt's semantic
verdict and its reasoning, when `self_verification=True` — both `None` otherwise, or if the first
attempt was already mechanically broken), `cascade_mode_level`/`cascade_mode_attempts`/
`cascade_mode_prompts`/`cascade_mode_prompt_tokens` and `adaptive_rag_level`/
`adaptive_rag_attempts`/`adaptive_rag_prompts`/`adaptive_rag_prompt_tokens` (which rung the first
attempt used, how many were tried, and each tried rung's prompt/token count, when
`cascade_mode=True`/`adaptive_rag=True` respectively — `None`/`0`/empty otherwise), and
`retrieved_example_ids`/`retrieved_example_distances` for RAG techniques (`None` otherwise).

**`save_evaluation_report` persists a report as a `.pkl`/`.xlsx` pair**, one per (model,
technique) — named `evaluating_text2cypher_{model}_{technique}.{pkl,xlsx}`:

```python
from text2cypher_composer import save_evaluation_report

paths = save_evaluation_report(report, "evaluating_cypher_jaccard RTT/gpt-4o-mini")
# {"pkl": PosixPath(".../evaluating_text2cypher_gpt-4o_Schema.pkl"),
#  "xlsx": PosixPath(".../evaluating_text2cypher_gpt-4o_Schema.xlsx")}
```

The `.pkl` holds `report.to_dataframe()` as-is — `prompt`/`gold_data`/`predicted_data`/
`retrieved_example_*` stay native Python lists/dicts, and `executed`/`pass@1`..`pass@k`/`rescued`/
`self_verification_passed` stay real Python `bool`s, no extra dependency needed. The `.xlsx` is
the same table with those list/dict columns stringified (Excel has no list/dict type) and every
boolean column mapped to `1`/`0`/blank instead — spreadsheet software otherwise renders Python
`bool` in its own *display* locale (e.g. `VERO`/`FALSO` in Italian Excel, not filterable/sortable
as the `TRUE`/`FALSE` the cell's actual value implies) — and needs the optional `excel`
dependency:

```bash
pip install "text2cypher-composer[excel]"
```

## Web app

A visual pipeline builder, inspired by [Orange](https://orangedatamining.com/): place widgets on a
canvas, connect them, run the pipeline and inspect what each step produced.

```bash
pip install "text2cypher-composer[webapp]"   # add the rag/anthropic/... extras you need: [webapp,rag]
text2cypher-composer-app                     # opens http://127.0.0.1:8321
```

(`--port` changes the port, `--no-browser` doesn't open the browser;
`python -m text2cypher_composer.webapp` is equivalent.) Model API keys are read from the
environment the app is started in.

A short tutorial opens the first time you use the app, and again from the Tutorial button. You can
skip it at any step. In brief:

1. Set your Neo4j connection from the top bar.
2. Choose an example from the list, such as "Schema with rescue".
3. Click Question and write your question; click Model to choose the LLM.
4. Press Run, then click Cypher, Table or Chart to see the result.
5. Add widgets from the left, and drag from one to another to connect them.

Set the Neo4j connection once, with the button in the top bar: every Neo4j widget uses it for the
fields left empty, and you can still fill them in to use another database in one pipeline. Without a
saved connection, the `NEO4J_*` variables are used. A widget with a different address never receives
the saved password.

- **The technique follows from the connections.** A Schema widget and a Retriever connected to
  Generate Cypher make `"Schema+RAG"`; with neither it's `"vanilla"`. RAG judge, Rescue, Cascade,
  Adaptive RAG and Self-verification widgets map to the `run()` options of the same name.
- **Same results as the library.** The canvas is translated into one `run()` call per Generate
  Cypher widget, so a pipeline can do what `run()` can. Combinations it doesn't allow, such as Rescue
  with Cascade, and connections that can't be made are explained under the canvas. "Copy as Python" gives the equivalent script.
- **Tables and charts are automatic.** Table shows the rows, sortable and exportable as CSV. Chart
  picks a number, bars, a line, a scatter plot or a histogram from the columns' types; type and
  columns can also be set by hand. This happens in the browser, without any LLM call.
- **To see just the prompt**, make Prompt the pipeline's only output: Run then stops there
  (`dry_run`), leaving out the retry widgets. `llm_pruning` and RAG judge still call the model.
- **The model menu** lists what your API keys give access to, fine-tuned models included.
- **Other models.** Model endpoint connects to an OpenAI-compatible server (Ollama, LM Studio, vLLM,
  llama.cpp, a gateway). Local model loads a Hugging Face model, with an optional LoRA adapter, on the
  computer running the app; it needs the `finetune` extra and, for most models, an NVIDIA GPU.
- **Benchmarks.** Use a Benchmark widget in place of Question to run a pipeline on a whole set of
  questions with their ground truth, uploaded as JSON, JSONL or CSV with a `question` and a `cypher`
  column. With several files, each one is a level. Benchmark metrics shows pass@k, coverage, Jaccard,
  Jaro-Winkler and Levenshtein, overall and by level, computed by
  [`evaluate_technique`](#bulk-evaluation), and points out ground truths that fail or return nothing.
  Table lists every question; Compare shows which questions only one pipeline gets right. You can
  limit the run to a random sample, always the same one, and stop it keeping the results so far.
- **Fine-tuning.** The Fine-tuning page trains a LoRA adapter with [`finetune_lora`](#fine-tuning-your-own-model)
  on uploaded questions and queries. It keeps a part of every level for testing, shows progress and
  loss, and adds the trained model to the canvas. The test part becomes a benchmark: training
  examples sharing a question or a query with it are left out. Trainings go on when the app is closed.
  It needs the `finetune` extra and, realistically, an NVIDIA GPU. To use a server's GPU, start the app there with
  `--no-browser`, run `ssh -L 8321:127.0.0.1:8321 user@server` on your computer and open
  `http://127.0.0.1:8321`. The training examples can also be downloaded in chat format, for hosted
  services.
- **Saving results.** Save data (CSV, Excel, JSON), Save chart (PNG, SVG) and Save run (a JSON file with
  the result, the pipeline and its Python code) download files on request or after every run.
- **Save and Open** at the top store the pipeline itself, as a JSON file. The list at the top holds the examples and the files you opened,
  and shows the one you're working on.
- **Clear all**, on the canvas, removes every widget and connection and starts a new pipeline. It asks first
  if there are unsaved changes. The files you opened and the saved Neo4j connection stay.
- **Export image**, on the canvas, saves the whole pipeline as an SVG or as a PNG at 200, 300 or 400 dpi,
  for papers and slides.
- **Assistant.** It explains the app, looks for what's wrong with your pipeline and suggests how to improve
  it. When it recommends changing some settings, you can apply the proposal with a click, and undo it.
  It's off until you agree to turn it on, once a model is set on the canvas, and uses that same model. With
  several models you choose one, and when you add another it asks whether to switch. On the Fine-tuning
  page it also helps to choose the training settings, and to understand a training's loss or failure. It
  receives your messages, the canvas and the last queries, errors and metrics (on the Fine-tuning page, also
  its settings and the progress and logs of your trainings), but no passwords, keys, addresses, training
  examples or database rows. Its requests are billed like any other.
- **Several pipelines** can share a canvas, to try techniques on the same question. Connect their
  results to a Compare widget to see side by side their rows (which are shared, which aren't, and
  the Jaccard and coverage metrics of [`evaluate_technique`](#bulk-evaluation)), queries, charts,
  prompt tokens and time.

The app only accepts requests from your own computer, and opens Neo4j sessions in read mode, so
generated queries that try to write are refused. A database user with read-only permissions is
still the safest choice. Passwords are never written to saved pipelines or exported code. The saved
connection's password is stored unencrypted in a file only your user account can read (on Windows, with
your folder's permissions), unless you choose not to remember it. The connection, uploaded
benchmarks and trained models are kept in `~/.text2cypher-composer` (`TEXT2CYPHER_COMPOSER_HOME`
changes the folder).

## Contributing

This library **composes** a fixed set of techniques behind `run()` — adding a new one (a new
prompt template, plugged into the same schema/RAG/validation/rescue machinery every existing
technique shares) is the most natural contribution. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the step-by-step guide, including how to propose it and
open a pull request if you don't already have push access to this repository.

## Acknowledgements

The web app's visual interface is inspired by [Orange Data Mining](https://orangedatamining.com/),
developed by the Bioinformatics Lab at the University of Ljubljana, Slovenia, with the open source
community. It doesn't use Orange's code.

> Demšar et al. (2013). Orange: Data Mining Toolbox in Python. *Journal of Machine Learning
> Research*, 14, 2349–2353.
