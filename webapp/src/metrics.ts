import type { BenchmarkRow, BenchmarkRun, Row } from "./types";

export const average = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0);

/** The metrics shown for a set of evaluated questions, each between 0 and 1. */
export function metrics(rows: BenchmarkRow[], k: number): [string, number][] {
  const mean = (value: (r: BenchmarkRow) => unknown) => average(rows.map((r) => Number(value(r))));
  return [
    ...Array.from({ length: k }, (_, i): [string, number] => [`pass@${i + 1}`, mean((r) => r[`pass@${i + 1}`])]),
    ["Coverage", mean((r) => r.coverage)],
    ["Jaccard", mean((r) => r.jaccard)],
    ["Jaro-Winkler", mean((r) => r.jaro_winkler)],
    ["Levenshtein", mean((r) => r.levenshtein)],
    ["Queries executed", mean((r) => r.executed)],
  ];
}

export function levels(rows: BenchmarkRow[]): string[] {
  return [...new Set(rows.flatMap((r) => (r.level === undefined || r.level === null ? [] : [String(r.level)])))];
}

/** Questions whose ground truth returned nothing: any empty or failed answer counts as right. */
export const emptyTruths = (rows: BenchmarkRow[]) => rows.filter((r) => r.gold_rows === 0);

/** Pairs the questions two runs have both evaluated. */
export function pairs(a: BenchmarkRow[], b: BenchmarkRow[]): [BenchmarkRow, BenchmarkRow][] {
  const waiting = new Map<string, BenchmarkRow[]>();
  const key = (r: BenchmarkRow) => JSON.stringify([r.question, r.gold_cypher]);
  for (const r of b) waiting.set(key(r), [...(waiting.get(key(r)) ?? []), r]);
  return a.flatMap((r) => {
    const match = waiting.get(key(r))?.shift();
    return match ? [[r, match] as [BenchmarkRow, BenchmarkRow]] : [];
  });
}

/** The benchmark's averages as rows, for the chart widgets. */
export const metricRows = (b: BenchmarkRun): Row[] => metrics(b.rows, b.summary?.k ?? 1).map(([metric, mean]) => ({ metric, mean }));

/** Seconds as people say them: 45 s, 12 min, 3 h 5 min. */
export function duration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h${minutes % 60 ? ` ${minutes % 60} min` : ""}`;
}
