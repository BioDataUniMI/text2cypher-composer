"""Schema representation modes: how the graph schema is derived/pruned for the prompt.

Ported from the miRNAKG schema-representation notebook (itself following
"The Impact of Schema Representation in the Text2Cypher Task",
https://doi.org/10.48550/arXiv.2505.05118), plus a new LLM-driven pruning mode
and a schema-grounded information-extraction mode (`ie_extraction`).

`exact_match`/`ner_exact_match`/`similarity` need no NLP dependency from this
package itself — the caller supplies an already-loaded NLP pipeline (e.g. a
spaCy `Language`) via `nlp`; this module only calls it (`nlp(text)`,
`nlp.vocab[...]`, token `.similarity()`/`.is_alpha`/`.has_vector`), the same
duck-typed "bring your own model" pattern `resolve_model` uses for `model`.
`ie_extraction` follows the same pattern via `ie_engine` — see `ie_prune` —
though `schemalink_adapter.schemalink_ie_engine()` ships a ready-made one
backed by the real `schemalink-engine` PyPI package.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .schema import format_schema, get_schema, get_structured_schema
from .techniques import (
    ALL_SCHEMA_COMPONENTS,
    CascadeModeLevel,
    CascadeStrategy,
    CascadeStrategyLike,
    DEFAULT_SCHEMA_COMPONENTS,
    SchemaComponent,
    SchemaComponentLike,
    SchemaMode,
    SchemaModeLike,
)


def _normalize_tokens(text: str) -> List[str]:
    """lowercase, drop punctuation/underscores/hyphens, split, light de-pluralize."""
    if not text:
        return []
    text = text.lower()
    text = re.sub(r"[_\-]", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in tokens]


def _mentioned(term: str, question_tokens: List[str], min_len: int = 2) -> bool:
    term_norm = " ".join(_normalize_tokens(term))
    if not term_norm:
        return False
    return any(tok in term_norm for tok in question_tokens if len(tok) >= min_len)


def _lexical_overlap_score(term: str, question_tokens: Iterable[str]) -> int:
    """How many normalized tokens `term` shares with `question_tokens` -- a cheap, dependency-free
    lexical similarity used to rank relationship patterns for `narrow_top2_relationships`. Unlike
    `_mentioned` (substring containment, used to decide inclusion/exclusion), this returns a score
    used to rank/order candidates that are already all included."""
    return len(set(_normalize_tokens(term)) & set(question_tokens))


def _normalize_components(components: Iterable[SchemaComponentLike]) -> "set[SchemaComponent]":
    return {SchemaComponent(c) for c in components}


def _relationship_type_names(structured_schema: Dict[str, Any]) -> List[str]:
    """Every relationship type in the schema, including the ones without properties.

    `rel_props` only lists types that have at least one property, so types are also read from
    `relationships`. Those in `rel_props` come first, then the others in schema order.
    """
    rel_props = structured_schema.get("rel_props", {}) or {}
    relationships = structured_schema.get("relationships", []) or []
    return list(dict.fromkeys([*rel_props, *(r["type"] for r in relationships if r.get("type"))]))


def _filter_props(
    all_props: Dict[str, List[Dict[str, Any]]],
    keep: Optional[Dict[str, List[str]]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Narrow each entry's property list to `keep[key]`, if given.

    `keep=None` leaves every property in place. When `keep` is given but a
    key's kept-property list is empty (nothing matched), that key's
    properties are left unfiltered too — an entity/relationship type with no
    properties left isn't useful, so this favors over- over under-inclusion,
    mirroring `_apply_selection`'s fallback to the full schema when no label
    is selected at all.
    """
    if keep is None:
        return all_props
    result = {}
    for key, props in all_props.items():
        kept_names = set(keep.get(key, []))
        filtered = [p for p in props if p.get("property") in kept_names]
        result[key] = filtered or props
    return result


def _apply_selection(
    structured_schema: Dict[str, Any],
    node_labels: List[str],
    relationship_types: List[str],
    node_properties: Optional[Dict[str, List[str]]] = None,
    relationship_properties: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Build a pruned structured schema from a selected set of labels/rel types.

    Falls back to the full, unpruned schema if no known node label was
    selected. Relationships are kept if their type was explicitly selected;
    otherwise (no relationship types selected), a relationship is kept when
    both its endpoints are among the selected node labels. `node_properties`/
    `relationship_properties` (label/type -> property names to keep), if
    given, additionally narrow each selected label's/type's property list
    (see `_filter_props`); by default every property of a selected label/type
    is kept, as before.
    """
    node_props = structured_schema.get("node_props", {}) or {}
    selected_nodes = [n for n in node_labels if n in node_props]
    if not selected_nodes:
        return structured_schema
    selected_node_set = set(selected_nodes)

    relationships = structured_schema.get("relationships", []) or []
    rel_props = structured_schema.get("rel_props", {}) or {}
    selected_rel_types = set(relationship_types) & set(_relationship_type_names(structured_schema))

    if selected_rel_types:
        pruned_relationships = [r for r in relationships if r.get("type") in selected_rel_types]
    else:
        pruned_relationships = [
            r
            for r in relationships
            if r.get("start") in selected_node_set and r.get("end") in selected_node_set
        ]

    kept_rel_types = {r.get("type") for r in pruned_relationships}

    pruned_node_props = _filter_props({n: node_props[n] for n in selected_nodes}, node_properties)
    pruned_rel_props = _filter_props(
        {t: rel_props[t] for t in kept_rel_types if t in rel_props}, relationship_properties
    )

    return {
        "node_props": pruned_node_props,
        "relationships": pruned_relationships,
        "rel_props": pruned_rel_props,
        "metadata": structured_schema.get("metadata", {}),
    }


def _new_properties(new_props: List[Dict[str, Any]], old_props: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    old_names = {p.get("property") for p in old_props}
    return [p for p in new_props if p.get("property") not in old_names]


def _props_delta(
    new: Dict[str, List[Dict[str, Any]]], old: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, List[Dict[str, Any]]]:
    """A label/type -> properties mapping's delta: new labels/types whole, shared ones narrowed
    to just the properties `old` didn't already have for them; a label/type with nothing new
    (already fully present in `old`) is dropped entirely."""
    delta: Dict[str, List[Dict[str, Any]]] = {}
    for key, props in new.items():
        if key not in old:
            delta[key] = props
        else:
            new_props = _new_properties(props, old[key])
            if new_props:
                delta[key] = new_props
    return delta


def schema_delta(new: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
    """The elements present in `new` but not already present in `old` — used by
    `resolve_cascade_mode_levels`'s `strategy="delta"` (the "Incremental delta cascade") to show
    each cascade rung only the schema it hasn't already shown at a previous rung, instead of
    repeating everything seen so far.

    A node/relationship label/type entirely absent from `old` is included whole; one present in
    both keeps only the properties `old` didn't already list for it (so a label narrowed in `old`
    and widened in `new` contributes only its *new* properties, not the whole label again — see
    `_props_delta`); a label/type identical in both (nothing new) is dropped entirely.
    Relationships are a set difference on `(start, type, end)`. Same `{node_props, relationships,
    rel_props, metadata}` shape `_apply_selection`/`format_schema` already operate on.
    """
    old_relationship_keys = {
        (r.get("start"), r.get("type"), r.get("end")) for r in (old.get("relationships") or [])
    }
    delta_relationships = [
        r
        for r in (new.get("relationships") or [])
        if (r.get("start"), r.get("type"), r.get("end")) not in old_relationship_keys
    ]

    return {
        "node_props": _props_delta(new.get("node_props") or {}, old.get("node_props") or {}),
        "relationships": delta_relationships,
        "rel_props": _props_delta(new.get("rel_props") or {}, old.get("rel_props") or {}),
        "metadata": new.get("metadata", {}),
    }


def _merge_props(
    a: Dict[str, List[Dict[str, Any]]], b: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, List[Dict[str, Any]]]:
    """Union two label/type -> properties mappings: `b`'s properties are appended to `a`'s for a
    shared key (deduplicated by property name), `a`'s order wins on ties. Used by
    `_merge_structured`."""
    merged: Dict[str, List[Dict[str, Any]]] = {k: list(v) for k, v in a.items()}
    for key, props in b.items():
        if key not in merged:
            merged[key] = props
        else:
            seen_names = {p.get("property") for p in merged[key]}
            merged[key] = merged[key] + [p for p in props if p.get("property") not in seen_names]
    return merged


def _merge_structured(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Union two structured schemas -- used by `resolve_cascade_mode_levels`'s
    `strategy=CascadeStrategy.DELTA` to track everything a cascade has shown across *all* previous
    rungs (not just the immediately previous one), so a later rung's compact inventory
    (`_format_seen_schema`) and delta (`schema_delta`) are computed against the full accumulated
    picture. Node/relationship-type properties are unioned by property name (`_merge_props`);
    relationships are unioned as a `(start, type, end)` set, `a`'s order wins.
    """
    a_rel_keys = {(r.get("start"), r.get("type"), r.get("end")) for r in (a.get("relationships") or [])}
    merged_relationships = list(a.get("relationships") or [])
    for r in b.get("relationships") or []:
        key = (r.get("start"), r.get("type"), r.get("end"))
        if key not in a_rel_keys:
            merged_relationships.append(r)
            a_rel_keys.add(key)

    return {
        "node_props": _merge_props(a.get("node_props") or {}, b.get("node_props") or {}),
        "relationships": merged_relationships,
        "rel_props": _merge_props(a.get("rel_props") or {}, b.get("rel_props") or {}),
        "metadata": a.get("metadata") or b.get("metadata") or {},
    }


_SEEN_SCHEMA_HEADER = "Schema already shown at an earlier, failed attempt:"
_NEW_SCHEMA_HEADER = "Additional schema, not shown above:"


def _format_seen_schema(seen_structured: Dict[str, Any]) -> str:
    """A short reminder of everything a previous cascade rung already showed the model -- property
    names/types via the terse (`is_enhanced=False`) `format_schema` style (no per-property
    examples/statistics), regardless of the cascade's own `is_enhanced` setting. Used by
    `resolve_cascade_mode_levels`'s `strategy=CascadeStrategy.DELTA` so a later rung's prompt --
    still a fresh, self-contained generation, no conversation history -- lets the model correctly
    reference a label/type it already saw, without repeating the enhanced-mode verbosity of a full
    re-statement. Returns `""` if `seen_structured` is empty (nothing shown yet).
    """
    if not (
        seen_structured.get("node_props") or seen_structured.get("relationships") or seen_structured.get("rel_props")
    ):
        return ""
    return _SEEN_SCHEMA_HEADER + "\n" + format_schema(seen_structured, is_enhanced=False)


def _format_delta_rung(new_structured: Dict[str, Any], seen_structured: Dict[str, Any], is_enhanced: bool) -> str:
    """A `strategy=CascadeStrategy.DELTA` rung's prompt text after the first: a compact inventory
    of everything shown so far (`_format_seen_schema`) plus only the elements `new_structured` adds
    on top of it (`schema_delta`), formatted at the cascade's own `is_enhanced` level. Falls back to
    just the delta text if nothing has been shown yet."""
    delta_text = format_schema(schema_delta(new_structured, seen_structured), is_enhanced=is_enhanced)
    seen_text = _format_seen_schema(seen_structured)
    if not seen_text:
        return delta_text
    return seen_text + "\n\n" + _NEW_SCHEMA_HEADER + "\n" + delta_text


def _relationship_neighbors(structured_schema: Dict[str, Any], labels: Iterable[str]) -> "set[str]":
    """Node labels connected to any of `labels` by a relationship, in either direction.

    Treats `structured_schema["relationships"]` as an undirected adjacency between labels — each
    `(:A)-[:R]->(:B)` pattern is an edge between `A` and `B` for reachability purposes, direction
    only matters for the Cypher pattern text itself, not for what's structurally "nearby".
    """
    label_set = set(labels)
    neighbors: "set[str]" = set()
    for r in structured_schema.get("relationships") or []:
        start, end = r.get("start"), r.get("end")
        if start in label_set and end is not None:
            neighbors.add(end)
        if end in label_set and start is not None:
            neighbors.add(start)
    return neighbors


def expand_labels_by_hops(structured_schema: Dict[str, Any], start_labels: Iterable[str], hops: int) -> List[str]:
    """BFS out from `start_labels` over `structured_schema`'s relationships, `hops` hops deep.

    Returns every label reached within `hops` hops (`start_labels` included). Used by
    `two_hop_expansion_prune` -- a standalone structural pruning utility, not currently one of
    `resolve_cascade_mode_levels`'s cascade rungs.
    """
    reached = set(start_labels)
    frontier = set(start_labels)
    for _ in range(hops):
        frontier = _relationship_neighbors(structured_schema, frontier) - reached
        if not frontier:
            break
        reached |= frontier
    return list(reached)


def two_hop_expansion_prune(
    structured_schema: Dict[str, Any], narrow_labels: Iterable[str], hops: int = 2
) -> Dict[str, Any]:
    """A purely structural pruning: `narrow_labels`'s neighborhood, `hops` hops out.

    `narrow_labels`'s structural neighborhood, `hops` hops out over the full schema treated as a
    graph of node labels connected by relationships (see `expand_labels_by_hops`) — every node
    label and relationship reachable, `narrow_labels` included. Every property of a reached
    label/type is kept, and a relationship survives iff both its endpoints were reached — the same
    "nodes only" semantics `_apply_selection` already gives `exact_match_prune`'s
    `DEFAULT_SCHEMA_COMPONENTS`, just with the label selection coming from graph reachability
    instead of question-matching.
    """
    expanded_labels = expand_labels_by_hops(structured_schema, narrow_labels, hops)
    return _apply_selection(structured_schema, expanded_labels, [])


def narrow_top2_relationships(
    structured_schema: Dict[str, Any], question: str, top_k: int = 2
) -> Dict[str, Any]:
    """Restrict `structured_schema`'s relationships to the `top_k` patterns per `(start, end)`
    endpoint pair, ranked by lexical token-overlap between each pattern's relationship type and
    `question` (see `_lexical_overlap_score`) -- ties keep their original relative order. A pair
    with `top_k` or fewer patterns keeps all of them, untouched.

    This is the "top2" tightening `resolve_cascade_mode_levels` applies, for
    `strategy=CascadeStrategy.DELTA`, on top of the `"nodes_only"` rung's own selection (not the
    mode's `ALL_SCHEMA_COMPONENTS` narrow, which can itself already be too wide) to build
    `"true_narrow_top2"`, the first rung -- when a node-label pair is connected by several
    relationship types, this keeps only the ones most likely relevant to the question, instead of
    all of them. Purely lexical and structural, independent of `mode` and needing no
    `nlp`/`llm`/`ie_engine`, like `two_hop_expansion_prune`. `node_props` is left untouched --
    only `relationships`/`rel_props` are narrowed further, to whichever relationship types survive
    the trim.
    """
    question_tokens = _normalize_tokens(question)
    relationships = structured_schema.get("relationships") or []

    groups: Dict[Tuple[Optional[str], Optional[str]], List[Dict[str, Any]]] = {}
    for r in relationships:
        groups.setdefault((r.get("start"), r.get("end")), []).append(r)

    kept: List[Dict[str, Any]] = []
    for group in groups.values():
        ranked = sorted(
            group, key=lambda r: _lexical_overlap_score(r.get("type", ""), question_tokens), reverse=True
        )
        kept.extend(ranked[:top_k])

    kept_types = {r.get("type") for r in kept}
    rel_props = structured_schema.get("rel_props", {}) or {}
    return {
        "node_props": structured_schema.get("node_props", {}) or {},
        "relationships": kept,
        "rel_props": {t: props for t, props in rel_props.items() if t in kept_types},
        "metadata": structured_schema.get("metadata", {}),
    }


def exact_match_prune(
    structured_schema: Dict[str, Any],
    question: str,
    components: Iterable[SchemaComponentLike] = DEFAULT_SCHEMA_COMPONENTS,
) -> Dict[str, Any]:
    """Keep schema elements mentioned (substring match) in `question`.

    `components` selects which schema element kinds are matched against the
    question (see `SchemaComponent`); by default only entity types (node
    labels) are matched, exactly as before. Node labels always anchor the
    selection — their matches decide which node types, and (via shared
    endpoints) which relationships, survive. Enabling `RELATIONSHIP_TYPES`
    additionally matches relationship type names directly, instead of only
    inferring kept relationships from selected node labels' endpoints.
    Enabling `NODE_PROPERTIES`/`RELATIONSHIP_PROPERTIES` additionally narrows
    each selected label's/type's properties to the ones mentioned.
    """
    components = _normalize_components(components)
    q_tokens = _normalize_tokens(question)
    node_props = structured_schema.get("node_props", {}) or {}
    rel_props = structured_schema.get("rel_props", {}) or {}

    mentioned_nodes = [n for n in node_props if _mentioned(n, q_tokens)]

    mentioned_rel_types = (
        [t for t in _relationship_type_names(structured_schema) if _mentioned(t, q_tokens)]
        if SchemaComponent.RELATIONSHIP_TYPES in components
        else []
    )

    node_properties = None
    if SchemaComponent.NODE_PROPERTIES in components:
        node_properties = {
            n: [p.get("property") for p in props if _mentioned(p.get("property", ""), q_tokens)]
            for n, props in node_props.items()
        }

    relationship_properties = None
    if SchemaComponent.RELATIONSHIP_PROPERTIES in components:
        relationship_properties = {
            t: [p.get("property") for p in props if _mentioned(p.get("property", ""), q_tokens)]
            for t, props in rel_props.items()
        }

    return _apply_selection(
        structured_schema,
        mentioned_nodes,
        mentioned_rel_types,
        node_properties=node_properties,
        relationship_properties=relationship_properties,
    )


def mask_entities(question: str, nlp: Any) -> str:
    """Replace each named entity span in `question` with its entity type label."""
    doc = nlp(question)
    masked = question
    for ent in reversed(list(doc.ents)):
        masked = masked[: ent.start_char] + ent.label_ + masked[ent.end_char :]
    return masked


def ner_exact_match_prune(
    structured_schema: Dict[str, Any],
    question: str,
    nlp: Any,
    components: Iterable[SchemaComponentLike] = DEFAULT_SCHEMA_COMPONENTS,
) -> Dict[str, Any]:
    """`exact_match_prune`, but named entities are masked first to reduce value/field-name confusion."""
    return exact_match_prune(structured_schema, mask_entities(question, nlp), components=components)


def _similarity_matcher(nlp: Any, question: str, threshold: float):
    """Build the `_similar(term) -> bool` closure `similarity_prune`/`similarity_prune_nodes_only` share."""
    qdoc = nlp(question.lower())
    q_tokens = [t for t in qdoc if t.is_alpha and t.has_vector]

    def _similar(term: str) -> bool:
        term = (term or "").lower().strip()
        if not term:
            return False
        lex = nlp.vocab[term]
        if not lex.has_vector:
            return False
        return any(qt.similarity(lex) >= threshold for qt in q_tokens)

    return _similar


def similarity_prune(
    structured_schema: Dict[str, Any], question: str, nlp: Any, threshold: float = 0.5
) -> Dict[str, Any]:
    """Keep labels/types/properties whose word-vector similarity to the question exceeds `threshold`.

    Unlike `exact_match_prune`, there is no full-schema fallback: if nothing
    is similar enough, the pruned schema is empty.
    """
    _similar = _similarity_matcher(nlp, question, threshold)

    node_props = structured_schema.get("node_props", {}) or {}
    pruned_node_props = {}
    for node_type, props in node_props.items():
        filtered = [p for p in props if _similar(node_type) or _similar(p.get("property", ""))]
        if filtered:
            pruned_node_props[node_type] = filtered

    relationships = structured_schema.get("relationships", []) or []
    pruned_relationships = [
        r
        for r in relationships
        if _similar(r.get("type", "")) or _similar(r.get("start", "")) or _similar(r.get("end", ""))
    ]

    rel_props = structured_schema.get("rel_props", {}) or {}
    pruned_rel_props = {}
    for rel_type, props in rel_props.items():
        filtered = [p for p in props if _similar(rel_type) or _similar(p.get("property", ""))]
        if filtered:
            pruned_rel_props[rel_type] = filtered

    return {
        "node_props": pruned_node_props,
        "relationships": pruned_relationships,
        "rel_props": pruned_rel_props,
        "metadata": structured_schema.get("metadata", {}),
    }


def similarity_prune_nodes_only(
    structured_schema: Dict[str, Any], question: str, nlp: Any, threshold: float = 0.5
) -> Dict[str, Any]:
    """`similarity_prune`, but only node-label similarity anchors the selection.

    A less aggressive fallback than `similarity_prune`: node labels are
    matched by word-vector similarity same as before, but relationship
    types/properties are not independently matched — instead, relationships
    are kept when both endpoints are among the selected labels, and every
    property of a selected label is kept (see `_apply_selection`), the same
    "nodes only" semantics `exact_match_prune`/`ner_exact_match_prune` get
    from `components=DEFAULT_SCHEMA_COMPONENTS`. Falls back to the full
    schema if no label is similar enough.
    """
    _similar = _similarity_matcher(nlp, question, threshold)
    node_props = structured_schema.get("node_props", {}) or {}
    matched_nodes = [n for n in node_props if _similar(n)]
    return _apply_selection(structured_schema, matched_nodes, [])


class SchemaSelection(BaseModel):
    """Node labels and relationship types from a Neo4j schema relevant to a question."""

    node_labels: List[str] = Field(
        default_factory=list,
        description="Node labels — must exactly match labels in the given schema — relevant to answering the question.",
    )
    relationship_types: List[str] = Field(
        default_factory=list,
        description="Relationship types — must exactly match types in the given schema — relevant to answering the question.",
    )


_LLM_PRUNING_SYSTEM = (
    "You select the minimal subset of a Neo4j graph schema needed to write a "
    "Cypher query answering a natural-language question. Only choose node "
    "labels and relationship types that literally appear in the schema below "
    "— never invent new ones. If unsure whether a label/type is needed, "
    "prefer including it over omitting it."
)
_LLM_PRUNING_TEMPLATE = "Schema:\n{schema}\n\nQuestion: {question}"


def _llm_select(structured_schema: Dict[str, Any], question: str, llm: Any) -> SchemaSelection:
    """The `llm.with_structured_output` call `llm_prune`/`llm_prune_nodes_only` share."""
    full_schema_text = format_schema(structured_schema, is_enhanced=True)
    prompt = ChatPromptTemplate.from_messages(
        [("system", _LLM_PRUNING_SYSTEM), ("human", _LLM_PRUNING_TEMPLATE)]
    )
    chain = prompt | llm.with_structured_output(SchemaSelection, method="json_schema")
    return chain.invoke({"schema": full_schema_text, "question": question})


def llm_prune(structured_schema: Dict[str, Any], question: str, llm: Any) -> Dict[str, Any]:
    """Ask `llm` (via structured/JSON-schema output) which labels/relationship types are relevant."""
    selection = _llm_select(structured_schema, question, llm)
    return _apply_selection(structured_schema, selection.node_labels, selection.relationship_types)


def llm_prune_nodes_only(structured_schema: Dict[str, Any], question: str, llm: Any) -> Dict[str, Any]:
    """`llm_prune`, but only the model's node-label selection is used.

    A less aggressive fallback than `llm_prune`: the model is still asked
    for both node labels and relationship types (same call), but only
    `node_labels` is used — relationships are instead kept via shared
    endpoints among the selected labels (see `_apply_selection`), the same
    "nodes only" semantics `exact_match_prune`/`ner_exact_match_prune` get
    from `components=DEFAULT_SCHEMA_COMPONENTS`.
    """
    selection = _llm_select(structured_schema, question, llm)
    return _apply_selection(structured_schema, selection.node_labels, [])


def structured_schema_to_linkml(
    structured_schema: Dict[str, Any],
    components: Iterable[SchemaComponentLike] = DEFAULT_SCHEMA_COMPONENTS,
) -> str:
    """Convert a structured Neo4j schema into a LinkML YAML schema for `ie_prune`.

    Generated for schema-grounded information extraction (e.g. SchemaLink,
    https://github.com/BioDataUniMI/schemalink-engine), not for ontology
    grounding — no `id_prefixes`/`annotations` are emitted, since `ie_prune`
    only needs entity/relation/attribute *presence*, not links to external
    ontology IDs.

    Each node label becomes a class (`is_a: NamedEntity`) named *exactly*
    like the label. If `RELATIONSHIP_TYPES` is in `components`, each
    relationship type additionally becomes a `Triple` class (named exactly
    like the type) plus a companion `"{type}__Predicate"` class — using the
    type's first start/end label pair as the subject/object range (a
    relationship type connecting more than one label pair only gets its
    first pair modeled; a documented simplification, not a limitation of the
    underlying schema). `NODE_PROPERTIES`/`RELATIONSHIP_PROPERTIES`, if in
    `components`, add each property as an untyped LinkML attribute on the
    corresponding class.

    This verbatim naming convention (class name == schema label/type) is
    exactly what `ie_prune` relies on to map the extraction engine's output
    keys back onto the original schema — don't rename classes downstream
    without updating `ie_prune` to match.
    """
    components = _normalize_components(components)
    node_props = structured_schema.get("node_props", {}) or {}
    rel_props = structured_schema.get("rel_props", {}) or {}
    relationships = structured_schema.get("relationships", []) or []

    classes: Dict[str, Any] = {}

    for label, props in node_props.items():
        node_class: Dict[str, Any] = {"is_a": "NamedEntity"}
        if SchemaComponent.NODE_PROPERTIES in components:
            node_class["attributes"] = {p.get("property"): {} for p in props if p.get("property")}
        classes[label] = node_class

    if SchemaComponent.RELATIONSHIP_TYPES in components:
        first_endpoints: Dict[str, Any] = {}
        for r in relationships:
            rel_type = r.get("type")
            if rel_type and rel_type not in first_endpoints:
                first_endpoints[rel_type] = (r.get("start"), r.get("end"))

        for rel_type in _relationship_type_names(structured_schema):
            props = rel_props.get(rel_type, [])
            start, end = first_endpoints.get(rel_type, (None, None))
            predicate_class = f"{rel_type}__Predicate"
            rel_class: Dict[str, Any] = {
                "is_a": "Triple",
                "slot_usage": {
                    "subject": {"range": start} if start else {},
                    "object": {"range": end} if end else {},
                    "predicate": {"range": predicate_class},
                },
            }
            if SchemaComponent.RELATIONSHIP_PROPERTIES in components:
                rel_class["attributes"] = {p.get("property"): {} for p in props if p.get("property")}
            classes[rel_type] = rel_class
            classes[predicate_class] = {
                "is_a": "RelationshipType",
                "attributes": {"id": {"pattern": rel_type}},
            }

    schema = {
        "id": "https://text2cypher-composer.local/generated-schema",
        "name": "generated_schema",
        "imports": ["ontogpt:core", "linkml:types"],
        "classes": classes,
    }
    return yaml.safe_dump(schema, sort_keys=False)


def _extraction_mentions(extraction: Dict[str, Any], class_name: str) -> List[Dict[str, Any]]:
    return (extraction.get(class_name) or {}).get("mentions", []) or []


def ie_prune(
    structured_schema: Dict[str, Any],
    question: str,
    ie_engine: Any,
    components: Iterable[SchemaComponentLike] = DEFAULT_SCHEMA_COMPONENTS,
) -> Dict[str, Any]:
    """Keep schema elements a schema-grounded IE engine actually found in `question`.

    Unlike `exact_match_prune`/`ner_exact_match_prune`, this does no substring
    matching itself: `structured_schema_to_linkml` turns `structured_schema`
    into a LinkML schema (restricted to what `components` asks for — see
    `SchemaComponent`), and `ie_engine` is called as `ie_engine(schema_yaml,
    question)`, the same "bring your own object" duck-typed pattern `nlp`/
    `llm` use elsewhere in this module. It must return a dict shaped like
    SchemaLink's (https://github.com/BioDataUniMI/schemalink-engine) output:
    `{class_name: {"mentions": [{...}, ...]}}`, one entry per class that was
    actually asked for, with an empty (or absent) `"mentions"` list for a
    class found nowhere in the text — the ontology-grounding fields
    SchemaLink can add to each mention (`"id"`, etc.) are ignored here.

    Node labels/relationship types are kept when their (verbatim-named)
    class has at least one mention. `NODE_PROPERTIES`/`RELATIONSHIP_PROPERTIES`
    narrow a kept label's/type's properties to whichever property names
    appear as keys in its mentions — as with `_apply_selection` generally, a
    label/type with no property keys found keeps every property, rather than
    being left with none.

    `schemalink_ie_engine()` (see `schemalink_adapter`) is a ready-made
    `ie_engine` backed by the real `schemalink-engine` PyPI package
    (`pip install schemalink-engine`) satisfying this exact contract — pass
    its result straight through as `ie_engine`.
    """
    components = _normalize_components(components)
    schema_yaml = structured_schema_to_linkml(structured_schema, components)
    extraction = ie_engine(schema_yaml, question)

    node_props = structured_schema.get("node_props", {}) or {}
    rel_props = structured_schema.get("rel_props", {}) or {}

    node_labels = [n for n in node_props if _extraction_mentions(extraction, n)]

    relationship_types = (
        [t for t in _relationship_type_names(structured_schema) if _extraction_mentions(extraction, t)]
        if SchemaComponent.RELATIONSHIP_TYPES in components
        else []
    )

    def _mentioned_properties(class_name: str, props: List[Dict[str, Any]]) -> List[str]:
        keys_seen: set = set()
        for mention in _extraction_mentions(extraction, class_name):
            keys_seen.update(mention.keys())
        return [p.get("property") for p in props if p.get("property") in keys_seen]

    node_properties = None
    if SchemaComponent.NODE_PROPERTIES in components:
        node_properties = {n: _mentioned_properties(n, props) for n, props in node_props.items()}

    relationship_properties = None
    if SchemaComponent.RELATIONSHIP_PROPERTIES in components:
        relationship_properties = {t: _mentioned_properties(t, props) for t, props in rel_props.items()}

    return _apply_selection(
        structured_schema,
        node_labels,
        relationship_types,
        node_properties=node_properties,
        relationship_properties=relationship_properties,
    )


def resolve_schema_text(
    graph: Any,
    mode: SchemaModeLike,
    question: str,
    llm: Optional[Any] = None,
    nlp: Optional[Any] = None,
    similarity_threshold: float = 0.5,
    schema_components: Iterable[SchemaComponentLike] = DEFAULT_SCHEMA_COMPONENTS,
    ie_engine: Optional[Any] = None,
    cache_schema: bool = True,
) -> str:
    """Compute the schema text to place in the prompt, per `mode` (see `SchemaMode`).

    `schema_components` is only used by `mode="exact_match"`/`"ner_exact_match"`/
    `"ie_extraction"` (see `SchemaComponent`); ignored otherwise. `cache_schema`
    is forwarded to `get_schema`/`get_structured_schema` — see their docstrings.
    """
    mode = SchemaMode(mode)

    if mode == SchemaMode.SCHEMA:
        return get_schema(graph, is_enhanced=False, cache_schema=cache_schema)

    if mode == SchemaMode.ENHANCED:
        return get_schema(graph, is_enhanced=True, cache_schema=cache_schema)

    if mode == SchemaMode.EXACT_MATCH:
        structured = get_structured_schema(graph, is_enhanced=True, cache_schema=cache_schema)
        return format_schema(
            exact_match_prune(structured, question, components=schema_components), is_enhanced=True
        )

    if mode == SchemaMode.NER_EXACT_MATCH:
        if nlp is None:
            raise ValueError(
                "schema_mode='ner_exact_match' requires an `nlp` argument: a loaded NLP "
                "pipeline with named-entity recognition (e.g. spaCy's en_ner_bionlp13cg_md)."
            )
        structured = get_structured_schema(graph, is_enhanced=True, cache_schema=cache_schema)
        return format_schema(
            ner_exact_match_prune(structured, question, nlp, components=schema_components), is_enhanced=True
        )

    if mode == SchemaMode.SIMILARITY:
        if nlp is None:
            raise ValueError(
                "schema_mode='similarity' requires an `nlp` argument: a loaded NLP pipeline "
                "with word vectors (e.g. spaCy's en_core_web_md)."
            )
        structured = get_structured_schema(graph, is_enhanced=False, cache_schema=cache_schema)
        return format_schema(
            similarity_prune(structured, question, nlp, threshold=similarity_threshold), is_enhanced=False
        )

    if mode == SchemaMode.LLM_PRUNING:
        if llm is None:
            raise ValueError("schema_mode='llm_pruning' requires a structured-output-capable model.")
        structured = get_structured_schema(graph, is_enhanced=True, cache_schema=cache_schema)
        return format_schema(llm_prune(structured, question, llm), is_enhanced=True)

    if mode == SchemaMode.IE_EXTRACTION:
        if ie_engine is None:
            raise ValueError(
                "schema_mode='ie_extraction' requires an `ie_engine` argument: a callable "
                "ie_engine(schema_yaml, question) -> dict performing schema-grounded "
                "information extraction — pass schemalink_ie_engine() for a ready-made one "
                "backed by the real schemalink-engine package (pip install schemalink-engine), "
                "or see `ie_prune` for the contract to implement your own."
            )
        structured = get_structured_schema(graph, is_enhanced=True, cache_schema=cache_schema)
        return format_schema(
            ie_prune(structured, question, ie_engine, components=schema_components), is_enhanced=True
        )

    raise ValueError(f"Unknown schema_mode: {mode}")


def resolve_cascade_mode_levels(
    graph: Any,
    mode: SchemaModeLike,
    question: str,
    llm: Optional[Any] = None,
    nlp: Optional[Any] = None,
    similarity_threshold: float = 0.5,
    ie_engine: Optional[Any] = None,
    skip_narrow: bool = False,
    cache_schema: bool = True,
    strategy: CascadeStrategyLike = CascadeStrategy.STANDARD,
) -> List[Tuple[CascadeModeLevel, str]]:
    """Resolve the schema text for each rung of the `cascade_mode` cascade, in order.

    Returns `[(level, schema_text), ...]`, trying progressively less
    aggressive pruning: `CascadeModeLevel.NARROW` (node labels,
    relationship types, and properties all narrowed to the question —
    `ALL_SCHEMA_COMPONENTS`; skipped entirely if `skip_narrow`),
    `CascadeModeLevel.NODES_ONLY` (only node labels matched —
    `DEFAULT_SCHEMA_COMPONENTS`; relationships kept via shared endpoints,
    every property of a selected label/type kept), then always
    `CascadeModeLevel.FULL` last (the unpruned schema — built by
    re-formatting the same `structured` schema already fetched above for the
    other rungs, not a second Neo4j round-trip). The *selection* each rung
    prunes down to is the same regardless of `strategy`.

    `mode` must be a pruning schema_mode — `"exact_match"`,
    `"ner_exact_match"`, `"similarity"`, `"llm_pruning"`, or
    `"ie_extraction"`. `"schema"`/`"enhanced"` have nothing to prune from and
    raise `ValueError`, same as passing `cascade_mode=True` for a
    non-schema technique would in `run()`. `llm`/`nlp`/`ie_engine` are
    required by the same modes `resolve_schema_text` requires them for.
    `cache_schema` is forwarded to `get_structured_schema` — see its
    docstring.

    `strategy` (default `CascadeStrategy.STANDARD`) controls what each rung's
    `schema_text` actually contains. `STANDARD` formats each rung's full
    structured schema, independently of the others (no memory of previous
    rungs, nothing held back).

    `DELTA` (the "Incremental delta cascade") instead:

    1. Replaces `"narrow"` with `"true_narrow_top2"`: instead of the mode's
       `ALL_SCHEMA_COMPONENTS` narrow (which can itself already be too wide
       — e.g. every relationship between two mentioned labels), it's built
       from `"nodes_only"`'s own selection (same node labels, every
       property, every inter-label relationship) with
       `narrow_top2_relationships` applied on top: when several
       relationship types connect the same node-label pair, only the
       `top_k=2` most lexically relevant to the question survive. This
       makes rung 1 a strict, cheap-to-fall-back-from subset of rung 2
       (same labels/properties, fewer relationship choices) instead of a
       differently-selected schema that might already be as wide as
       `"nodes_only"`.
    2. Shows every rung after the first not as its full structured schema,
       but as a compact inventory of everything shown at a previous rung
       (`_format_seen_schema` — property names/types, no examples/stats) plus
       only the elements newly introduced at this rung on top of that
       (`schema_delta`) — see `_format_delta_rung`. This keeps a rung's
       self-contained prompt (see below) from either repeating the full
       schema already sent in a failed earlier rung (expensive) or showing
       *only* the delta with no memory of what the model already knows
       (useless — the model would have no idea labels/types mentioned only
       in an earlier rung even exist). The "seen so far" tracked across rungs
       accumulates via `_merge_structured`, not just the immediately previous
       rung's selection, so a rung 3 correctly excludes what either rung 1 or
       rung 2 already showed.

    Every rung, under both strategies, is still a fresh, independent,
    self-contained prompt — no reference to a previous rung's generated
    query or why it needed to move on (deliberately unlike `rescue_prompt`'s
    fix-up mechanic); only the schema payload changes per rung.
    """
    mode = SchemaMode(mode)
    strategy = CascadeStrategy(strategy)
    if mode in (SchemaMode.SCHEMA, SchemaMode.ENHANCED):
        raise ValueError(
            f"schema_mode='{mode.value}' has nothing to prune — cascade_mode requires a "
            "pruning schema_mode (exact_match, ner_exact_match, similarity, llm_pruning, or "
            "ie_extraction)."
        )
    if mode in (SchemaMode.NER_EXACT_MATCH, SchemaMode.SIMILARITY) and nlp is None:
        raise ValueError(f"schema_mode='{mode.value}' requires an `nlp` argument.")
    if mode == SchemaMode.LLM_PRUNING and llm is None:
        raise ValueError("schema_mode='llm_pruning' requires a structured-output-capable model.")
    if mode == SchemaMode.IE_EXTRACTION and ie_engine is None:
        raise ValueError("schema_mode='ie_extraction' requires an `ie_engine` argument.")

    is_enhanced = mode != SchemaMode.SIMILARITY
    structured = get_structured_schema(graph, is_enhanced=is_enhanced, cache_schema=cache_schema)

    structured_levels: List[Tuple[CascadeModeLevel, Dict[str, Any]]] = []

    # Computed unconditionally (even if skip_narrow=True or strategy=DELTA skips the mode-specific
    # ALL_SCHEMA_COMPONENTS narrow below) -- it's always the NODES_ONLY rung, and for
    # strategy=DELTA it's also the base true_narrow_top2 is trimmed from (see below).
    if mode == SchemaMode.EXACT_MATCH:
        nodes_only = exact_match_prune(structured, question, components=DEFAULT_SCHEMA_COMPONENTS)
    elif mode == SchemaMode.NER_EXACT_MATCH:
        nodes_only = ner_exact_match_prune(structured, question, nlp, components=DEFAULT_SCHEMA_COMPONENTS)
    elif mode == SchemaMode.SIMILARITY:
        nodes_only = similarity_prune_nodes_only(structured, question, nlp, threshold=similarity_threshold)
    elif mode == SchemaMode.LLM_PRUNING:
        nodes_only = llm_prune_nodes_only(structured, question, llm)
    else:  # IE_EXTRACTION
        nodes_only = ie_prune(structured, question, ie_engine, components=DEFAULT_SCHEMA_COMPONENTS)

    if not skip_narrow:
        if strategy == CascadeStrategy.DELTA:
            # true_narrow_top2 is built from the *node-label* selection (the schema induced by
            # nodes_only -- same labels, every property, every inter-label relationship), not
            # from the mode's ALL_SCHEMA_COMPONENTS narrow: that narrow can itself already be too
            # wide (e.g. every relationship between two mentioned labels), so trimming on top of
            # it doesn't reliably produce a cheap, tight first rung. Trimming nodes_only's
            # relationships down to the top 2 per endpoint pair does.
            narrow = narrow_top2_relationships(nodes_only, question)
        elif mode == SchemaMode.EXACT_MATCH:
            narrow = exact_match_prune(structured, question, components=ALL_SCHEMA_COMPONENTS)
        elif mode == SchemaMode.NER_EXACT_MATCH:
            narrow = ner_exact_match_prune(structured, question, nlp, components=ALL_SCHEMA_COMPONENTS)
        elif mode == SchemaMode.SIMILARITY:
            narrow = similarity_prune(structured, question, nlp, threshold=similarity_threshold)
        elif mode == SchemaMode.LLM_PRUNING:
            narrow = llm_prune(structured, question, llm)
        else:  # IE_EXTRACTION
            narrow = ie_prune(structured, question, ie_engine, components=ALL_SCHEMA_COMPONENTS)
        structured_levels.append((CascadeModeLevel.NARROW, narrow))

    structured_levels.append((CascadeModeLevel.NODES_ONLY, nodes_only))

    structured_levels.append((CascadeModeLevel.FULL, structured))

    levels: List[Tuple[CascadeModeLevel, str]] = []
    if strategy == CascadeStrategy.DELTA:
        seen: Optional[Dict[str, Any]] = None
        for level, level_structured in structured_levels:
            if seen is None:
                text = format_schema(level_structured, is_enhanced=is_enhanced)
            else:
                text = _format_delta_rung(level_structured, seen, is_enhanced)
            levels.append((level, text))
            seen = level_structured if seen is None else _merge_structured(seen, level_structured)
    else:
        for level, level_structured in structured_levels:
            levels.append((level, format_schema(level_structured, is_enhanced=is_enhanced)))

    return levels
