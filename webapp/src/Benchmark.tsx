import { Upload } from "lucide-react";
import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { getBenchmarks, uploadBenchmark } from "./api";
import { emptyTruths, levels, metrics, pairs } from "./metrics";
import { DataTable } from "./Results";
import type { BenchmarkInfo, BenchmarkRow, BenchmarkRun, Row } from "./types";

export const percent = (v: number) => `${(v * 100).toFixed(1)}%`;

export function BenchmarkPicker({ id, value, onChange }: { id: string; value: string; onChange: (v: string) => void }) {
  const [known, setKnown] = useState<BenchmarkInfo[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const refresh = () => getBenchmarks().then(setKnown, (e) => setError(e.message));
  useEffect(() => {
    refresh();
  }, []);
  const upload = async (e: ChangeEvent<HTMLInputElement>) => {
    const chosen = [...(e.target.files ?? [])];
    e.target.value = "";
    if (!chosen.length) return;
    setError(null);
    try {
      const files = Object.fromEntries(await Promise.all(chosen.map(async (f) => [f.name, await f.text()] as const)));
      const { name } = await uploadBenchmark(files);
      onChange(name);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };
  const missing = known && value && !known.some((b) => b.name === value);
  return (
    <>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
        {(!value || missing || !known) && <option value={value}>{value ? `${value}${missing ? " (not uploaded here)" : ""}` : "Choose a benchmark"}</option>}
        {known?.map((b) => <option key={b.name} value={b.name}>{b.name} ({b.questions} questions)</option>)}
      </select>
      <div><button className="small" onClick={() => input.current!.click()}><Upload aria-hidden />Upload files</button></div>
      <input ref={input} type="file" accept=".json,.jsonl,.csv" multiple hidden onChange={upload} />
      <p className="note">JSON, JSONL or CSV with a question and a cypher column. With several files, each is a level.</p>
      {error && <p className="error">{error}</p>}
    </>
  );
}

export function Progress({ benchmark: b }: { benchmark: BenchmarkRun }) {
  return (
    <>
      {b.status === "running" && <progress max={b.total} value={b.done} aria-label="Questions evaluated" />}
      <p className="note">
        {b.done} of {b.total} questions, {b.seconds} s{b.status === "stopped" && ". Stopped: the averages cover only these questions."}
      </p>
      {b.error && <p className="error">Stopped by an error: {b.error}{b.done > 0 && "\nThe results so far are kept."}</p>}
    </>
  );
}

export function Metrics({ benchmark: b }: { benchmark: BenchmarkRun }) {
  const k = b.summary?.k ?? 1;
  const found = levels(b.rows);
  const empty = emptyTruths(b.rows);
  const groups: [string, BenchmarkRow[]][] = [["All", b.rows], ...found.map((l): [string, BenchmarkRow[]] => [l, b.rows.filter((r) => String(r.level) === l)])];
  const names = metrics([], k).map(([name]) => name);
  return (
    <>
      <Progress benchmark={b} />
      {b.rows.length > 0 && (
        <>
          <div className="table-scroll">
            <table>
              <thead><tr><td />{groups.map(([g, rows]) => <th key={g} scope="col">{g} ({rows.length})</th>)}</tr></thead>
              <tbody>{names.map((name, i) => (
                <tr key={name}><th scope="row">{name}</th>{groups.map(([g, rows]) => <td key={g} className="number">{percent(metrics(rows, k)[i][1])}</td>)}</tr>
              ))}</tbody>
            </table>
          </div>
          <p className="note">pass@1: the first answer holds all the values of the ground truth. The other metrics are averages over the first answers.</p>
          {empty.length > 0 && (
            <div className="warning">
              {empty.length} of these questions have a ground truth that returned no rows ({empty.filter((r) => r.gold_error).length} because it failed).
              On them, a query that fails or finds nothing counts as right.
              <details><summary>Show them</summary><ul>{empty.slice(0, 50).map((r, i) => <li key={i}>{r.question}{r.gold_error && ` – ${r.gold_error}`}</li>)}</ul></details>
            </div>
          )}
        </>
      )}
    </>
  );
}

export interface BenchmarkEntry {
  id: string;
  name: string;
  model: string;
  benchmark: BenchmarkRun;
}

export function CompareBenchmarks({ entries }: { entries: BenchmarkEntry[] }) {
  const [a, b] = entries;
  const k = Math.min(...entries.map((e) => e.benchmark.summary?.k ?? 1));
  const columns = entries.map((e) => metrics(e.benchmark.rows, k));
  const shared = pairs(a.benchmark.rows, b.benchmark.rows);
  const only = (x: 0 | 1) => shared.filter((p) => p[x]["pass@1"] && !p[1 - x]["pass@1"]);
  const rows = (list: [BenchmarkRow, BenchmarkRow][]): Row[] =>
    list.map(([l, r]) => ({ question: l.question, ground_truth: l.gold_cypher, [a.name]: l.generated_cypher, [b.name]: r.generated_cypher }));
  const both = shared.filter(([l, r]) => l["pass@1"] && r["pass@1"]).length;
  return (
    <>
      <section>
        <h3>Metrics</h3>
        <div className="table-scroll">
          <table>
            <thead><tr><td />{entries.map((e) => <th key={e.id} scope="col">{e.name}</th>)}</tr></thead>
            <tbody>
              <tr><th scope="row">Model</th>{entries.map((e) => <td key={e.id}>{e.model}</td>)}</tr>
              <tr><th scope="row">Questions</th>{entries.map((e) => <td key={e.id} className="number">{e.benchmark.done}</td>)}</tr>
              {columns[0].map(([name], i) => {
                const best = Math.max(...columns.map((c) => c[i][1]));
                const tie = columns.every((c) => c[i][1] === best);
                return (
                  <tr key={name}><th scope="row">{name}</th>{columns.map((c, j) => (
                    <td key={entries[j].id} className="number">{!tie && c[i][1] === best ? <strong>{percent(c[i][1])}</strong> : percent(c[i][1])}</td>
                  ))}</tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
      <section>
        <h3>{a.name} and {b.name}, question by question</h3>
        {shared.length < Math.max(a.benchmark.done, b.benchmark.done) && (
          <p className="warning">The two runs share {shared.length} questions: their averages above cover different sets.</p>
        )}
        <dl>
          <div><dt>Both right</dt><dd>{both}</dd></div>
          <div><dt>Only {a.name} right</dt><dd>{only(0).length}</dd></div>
          <div><dt>Only {b.name} right</dt><dd>{only(1).length}</dd></div>
          <div><dt>Both wrong</dt><dd>{shared.length - both - only(0).length - only(1).length}</dd></div>
        </dl>
        {([0, 1] as const).map((x) => only(x).length > 0 && (
          <details key={x}><summary>Only {[a, b][x].name} right</summary><DataTable rows={rows(only(x))} total={only(x).length} /></details>
        ))}
      </section>
    </>
  );
}
