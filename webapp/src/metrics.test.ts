import { expect, test } from "vitest";
import { duration, emptyTruths, levels, metrics, pairs } from "./metrics";
import type { BenchmarkRow } from "./types";

const row = (question: string, pass: boolean, extra: Partial<BenchmarkRow> = {}) =>
  ({ question, gold_cypher: "c", "pass@1": pass, coverage: pass ? 1 : 0.5, jaccard: 0, jaro_winkler: 1, levenshtein: 1, executed: true, gold_rows: 1, ...extra }) as BenchmarkRow;

test("metrics are averaged over the questions", () => {
  const result = Object.fromEntries(metrics([row("a", true), row("b", false)], 1));
  expect(result).toMatchObject({ "pass@1": 0.5, Coverage: 0.75, "Queries executed": 1 });
  expect(Object.fromEntries(metrics([], 1))["pass@1"]).toBe(0);
});

test("only questions both runs answered are paired, repeated ones once each", () => {
  const a = [row("x", true), row("x", false), row("only a", true)];
  const b = [row("x", false), row("only b", true), row("x", true)];
  expect(pairs(a, b).map(([l, r]) => [l["pass@1"], r["pass@1"]])).toEqual([[true, false], [false, true]]);
});

test("levels and empty ground truths are found", () => {
  const rows = [row("a", true, { level: "1hop" }), row("b", true, { level: "2hop", gold_rows: 0 }), row("c", true)];
  expect(levels(rows)).toEqual(["1hop", "2hop"]);
  expect(emptyTruths(rows).map((r) => r.question)).toEqual(["b"]);
});

test("durations are readable", () => {
  expect([5, 59.4, 60, 3599, 3600, 11100].map(duration)).toEqual(["5 s", "59 s", "1 min", "1 h", "1 h", "3 h 5 min"]);
});
