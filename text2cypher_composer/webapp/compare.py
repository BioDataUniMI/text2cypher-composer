"""Compares the rows two pipelines returned, with the library's own benchmark metrics."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List

from ..metrics import coverage_similarity, jaccard_similarity, normalized_levenshtein_similarity

Row = Dict[str, Any]

# the metrics align every row with every other: beyond this they'd take too long
MAX_ALIGNED_ROWS = 500


def _key(row: Row) -> str:
    """A row's values, whatever its columns are called and however they are ordered."""
    return json.dumps(sorted(json.dumps(v, sort_keys=True) for v in row.values()))


def _unmatched(keys: List[str], other: "Counter[str]") -> List[int]:
    left = Counter(other)
    out = []
    for i, key in enumerate(keys):
        if left[key] > 0:
            left[key] -= 1
        else:
            out.append(i)
    return out


def compare_results(cypher_a: str, rows_a: List[Row], cypher_b: str, rows_b: List[Row]) -> Dict[str, Any]:
    """`a` plays the ground truth's part in the metrics. `only_a`/`only_b` are row indexes."""
    keys_a, keys_b = [_key(r) for r in rows_a], [_key(r) for r in rows_b]
    only_a, only_b = _unmatched(keys_a, Counter(keys_b)), _unmatched(keys_b, Counter(keys_a))
    aligned = max(len(rows_a), len(rows_b)) <= MAX_ALIGNED_ROWS
    return {
        "common": len(rows_a) - len(only_a),
        "only_a": only_a,
        "only_b": only_b,
        "same_order": keys_a == keys_b,
        "jaccard": jaccard_similarity(cypher_a, rows_a, cypher_b, rows_b) if aligned else None,
        "coverage": coverage_similarity(cypher_a, rows_a, cypher_b, rows_b) if aligned else None,
        "levenshtein": normalized_levenshtein_similarity(cypher_a, cypher_b),
    }
