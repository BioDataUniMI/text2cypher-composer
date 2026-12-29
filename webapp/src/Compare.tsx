import { useEffect, useMemo, useState, type ReactNode } from "react";
import { compare } from "./api";
import { CompareBenchmarks, type BenchmarkEntry } from "./Benchmark";
import { Chart } from "./Chart";
import { buildChart, flatten } from "./chartData";
import { diff, type Piece } from "./diff";
import { DataTable } from "./Results";
import type { Comparison, Result } from "./types";

export interface Entry {
  id: string;
  name: string;
  result: Result;
  seconds: number;
  stale: boolean;
}

const percent = (v: number | null | undefined) => (v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`);

const attempts = (r: Result) => r.cascade_mode_attempts || r.adaptive_rag_attempts || r.rescue_attempts + 1;

const FACTS: [string, (e: Entry) => ReactNode][] = [
  ["Technique", (e) => e.result.technique],
  ["Model", (e) => e.result.model],
  ["Query executed", (e) => (e.result.executed ? "yes" : "no")],
  ["Rows", (e) => e.result.row_count ?? "–"],
  ["Queries generated", (e) => attempts(e.result)],
  ["First prompt, tokens", (e) => e.result.prompt_tokens ?? "–"],
  ["Matches the schema", (e) => percent(e.result.validation?.schema_score)],
  ["Matches the properties", (e) => percent(e.result.validation?.properties_score)],
  ["Time", (e) => `${e.seconds} s`],
];

const Query = ({ pieces }: { pieces: Piece[] }) => (
  <pre>{pieces.map((p, i) => (p.changed ? <mark key={i}>{p.text}</mark> : p.text))}</pre>
);

export function Compare({ entries, benchmarks }: { entries: Entry[]; benchmarks: BenchmarkEntry[] }) {
  if (benchmarks.length >= 2) return <CompareBenchmarks entries={benchmarks} />;
  if (benchmarks.length && entries.length) return <p className="note">A benchmark can only be compared with another benchmark.</p>;
  return <CompareAnswers entries={entries} />;
}

function CompareAnswers({ entries }: { entries: Entry[] }) {
  const [chosen, setChosen] = useState<[string, string]>(["", ""]);
  const usable = entries.filter((e) => !e.result.dry_run);
  if (usable.length < 2) {
    return <p className="note">Connect the results of at least two pipelines, then press Run.</p>;
  }
  const first = usable.find((e) => e.id === chosen[0]) ?? usable[0];
  const second = usable.find((e) => e.id === chosen[1] && e !== first) ?? usable.find((e) => e !== first)!;
  const questions = new Set(usable.map((e) => e.result.question));
  return (
    <>
      <section>
        <h3>Overview</h3>
        {questions.size > 1 && <p className="warning">These pipelines answered different questions.</p>}
        {usable.filter((e) => e.stale).map((e) => <p className="note" key={e.id}>{e.name} has changed since this run.</p>)}
        <div className="table-scroll">
          <table>
            <thead><tr><td />{usable.map((e) => <th key={e.id} scope="col">{e.name}</th>)}</tr></thead>
            <tbody>{FACTS.map(([label, value]) => (
              <tr key={label}><th scope="row">{label}</th>{usable.map((e) => <td key={e.id}>{value(e)}</td>)}</tr>
            ))}</tbody>
          </table>
        </div>
      </section>
      {usable.length > 2 && (
        <div className="pair">
          {[first, second].map((current, side) => (
            <div className="field" key={side}>
              <label htmlFor={`side-${side}`}>{side ? "With" : "Compare"}</label>
              <select id={`side-${side}`} value={current.id}
                onChange={(e) => setChosen(side ? [first.id, e.target.value] : [e.target.value, second.id])}>
                {usable.filter((e) => e !== (side ? first : second)).map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}
              </select>
            </div>
          ))}
        </div>
      )}
      <Pair a={first} b={second} />
    </>
  );
}

function Pair({ a, b }: { a: Entry; b: Entry }) {
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ra, rb] = [a.result, b.result];
  const comparable = !!ra.result && !!rb.result;
  useEffect(() => {
    setComparison(null);
    setError(null);
    if (!ra.result || !rb.result) return;
    let current = true;
    compare({ cypher: ra.cypher ?? "", rows: ra.result }, { cypher: rb.cypher ?? "", rows: rb.result }).then(
      (c) => current && setComparison(c),
      (e) => current && setError(e instanceof Error ? e.message : String(e)),
    );
    return () => {
      current = false;
    };
  }, [ra, rb]);
  const [left, right] = useMemo(() => diff(ra.cypher ?? "", rb.cypher ?? ""), [ra, rb]);
  const partial = [ra, rb].some((r) => (r.row_count ?? 0) > (r.result?.length ?? 0));

  return (
    <>
      <section>
        <h3>Rows</h3>
        {!comparable && <p className="note">Rows can't be compared: {[a, b].filter((e) => !e.result.result).map((e) => e.name).join(" and ")} didn't execute.</p>}
        {error && <p className="error">{error}</p>}
        {comparison && (
          <>
            <p className="verdict">{verdict(comparison)}</p>
            <dl>
              <div><dt>In both</dt><dd>{comparison.common}</dd></div>
              <div><dt>Only in {a.name}</dt><dd>{comparison.only_a.length}</dd></div>
              <div><dt>Only in {b.name}</dt><dd>{comparison.only_b.length}</dd></div>
              {comparison.jaccard !== null && <div><dt>Similarity (Jaccard)</dt><dd>{percent(comparison.jaccard)}</dd></div>}
              {comparison.coverage !== null && <div><dt>{a.name}'s values found in {b.name} (coverage)</dt><dd>{percent(comparison.coverage)}</dd></div>}
            </dl>
            <p className="note">Rows are matched by their values: column names and order don't matter.{partial && " Only the first 5000 rows of each result were compared."}</p>
            {([[a, comparison.only_a], [b, comparison.only_b]] as const).map(([e, only]) => only.length > 0 && (
              <details key={e.id}>
                <summary>Rows only in {e.name}</summary>
                <DataTable rows={only.map((i) => e.result.result![i])} total={only.length} />
              </details>
            ))}
          </>
        )}
      </section>
      <section>
        <h3>Queries</h3>
        {comparison && <p className="note">Text similarity (Levenshtein): {percent(comparison.levenshtein)}</p>}
        <div className="pair">
          {([[a, left], [b, right]] as const).map(([e, pieces]) => <div key={e.id}><h4>{e.name}</h4><Query pieces={pieces} /></div>)}
        </div>
      </section>
      {comparable && (
        <section>
          <h3>Charts</h3>
          <div className="pair">
            {[a, b].map((e) => <div key={e.id}><h4>{e.name}</h4><AutoChart result={e.result} /></div>)}
          </div>
        </section>
      )}
    </>
  );
}

function AutoChart({ result }: { result: Result }) {
  const chart = useMemo(() => buildChart(flatten(result.result ?? []), "auto"), [result]);
  return <Chart chart={chart} />;
}

function verdict(c: Comparison): string {
  if (c.only_a.length || c.only_b.length) return c.common ? "The results partly overlap." : "The results have no row in common.";
  if (!c.common) return "Both results are empty.";
  return c.same_order ? "The results are identical." : "Same rows, in a different order.";
}
