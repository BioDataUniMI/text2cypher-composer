import { ArrowDown, ArrowUp, Check, Copy, Download } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";
import { Chart } from "./Chart";
import { Metrics, Progress } from "./Benchmark";
import { buildChart, columnNames, flatten } from "./chartData";
import { metricRows } from "./metrics";
import type { BenchmarkRun, Message, Params, Result, Row, Run } from "./types";

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return <button className="small" onClick={copy}>{copied ? <Check aria-hidden /> : <Copy aria-hidden />}{copied ? "Copied" : label}</button>;
}

export function download(name: string, content: string | Blob, type: string) {
  const url = URL.createObjectURL(content instanceof Blob ? content : new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const Code = ({ text }: { text: string }) => (
  <div className="code"><CopyButton text={text} /><pre>{text}</pre></div>
);

const Facts = ({ items }: { items: [string, ReactNode][] }) => (
  <dl>{items.filter(([, v]) => v !== null && v !== undefined).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
);

const Messages = ({ messages }: { messages: Message[] }) => (
  <>{messages.map((m, i) => <div key={i}><h4>{m.role}</h4><Code text={m.content} /></div>)}</>
);

const show = (v: unknown): string => (v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v));

/** Quote a CSV cell; a leading formula character is escaped so spreadsheets don't execute it. */
export function csvCell(value: unknown): string {
  const text = show(value);
  const safe = typeof value === "string" && /^[=+\-@\t\r]/.test(text) ? `'${text}` : text;
  return /[",\r\n]/.test(safe) ? `"${safe.replaceAll('"', '""')}"` : safe;
}

export function toCsv(rows: Row[]): string {
  const columns = columnNames(rows);
  return [columns, ...rows.map((r) => columns.map((c) => r[c]))].map((r) => r.map(csvCell).join(",")).join("\r\n");
}

const PAGE = 200;

export function DataTable({ rows, total }: { rows: Row[]; total: number }) {
  const [sort, setSort] = useState<{ column: string; down: boolean } | null>(null);
  const [limit, setLimit] = useState(PAGE);
  const flat = useMemo(() => flatten(rows), [rows]);
  const columns = useMemo(() => columnNames(flat), [flat]);
  const sorted = useMemo(() => {
    if (!sort) return flat;
    const sign = sort.down ? -1 : 1;
    return [...flat].sort((a, b) => {
      const [x, y] = [a[sort.column], b[sort.column]];
      if (x == null || y == null) return x == y ? 0 : x == null ? 1 : -1; // empty cells always last
      return sign * (typeof x === "number" && typeof y === "number" ? x - y : show(x).localeCompare(show(y), undefined, { numeric: true }));
    });
  }, [flat, sort]);
  if (!rows.length) return <p className="note">The query returned no rows.</p>;

  const toggle = (column: string) =>
    setSort((s) => (s?.column !== column ? { column, down: false } : s.down ? null : { column, down: true }));
  return (
    <>
      <div className="toolbar">
        <span className="note">{total > rows.length ? `First ${rows.length} of ${total} rows` : `${total} ${total === 1 ? "row" : "rows"}`}</span>
        <button className="small" onClick={() => download("result.csv", toCsv(sorted), "text/csv")}><Download aria-hidden />CSV</button>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>{columns.map((c) => (
              <th key={c} aria-sort={sort?.column === c ? (sort.down ? "descending" : "ascending") : undefined}>
                <button onClick={() => toggle(c)}>{c}{sort?.column === c && (sort.down ? <ArrowDown aria-hidden /> : <ArrowUp aria-hidden />)}</button>
              </th>
            ))}</tr>
          </thead>
          <tbody>
            {sorted.slice(0, limit).map((r, i) => (
              <tr key={i}>{columns.map((c) => <td key={c} className={typeof r[c] === "number" ? "number" : ""}>{show(r[c])}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
      {sorted.length > limit && <button className="small" onClick={() => setLimit(limit + PAGE)}>Show {Math.min(PAGE, sorted.length - limit)} more</button>}
    </>
  );
}

function Examples({ result, judged }: { result: Result; judged: boolean }) {
  const retrieved = result.retrieved_examples;
  if (!retrieved) return null;
  if (judged && retrieved.judgments) {
    return (
      <ul className="cards">{retrieved.judgments.map((j) => (
        <li key={j.id} className={j.kept ? "" : "dropped"}>
          <strong>{j.relevance_score}/10 · {j.kept ? "kept" : "dropped"}</strong> <span className="note">{j.id}</span>
          <p>{j.reasoning}</p>
        </li>
      ))}</ul>
    );
  }
  return (
    <>
      {retrieved.judgments && <p className="note">These are the {retrieved.examples.length} examples kept by the RAG judge, out of {retrieved.judgments.length}.</p>}
      <ul className="cards">{retrieved.examples.map((e) => (
        <li key={e.id}>
          <strong>{e.question}</strong>
          <p className="note">{e.id}{e.distance !== null && ` · distance ${e.distance.toFixed(3)}`}</p>
          <Code text={e.cypher} />
        </li>
      ))}</ul>
    </>
  );
}

function Validation({ result }: { result: Result }) {
  const v = result.validation;
  if (!v) return null;
  const score = (s: number | null) => (s === null ? "no properties used" : `${Math.round(s * 100)}%`);
  const notes = [...v.syntax_metadata, ...v.schema_metadata, ...v.properties_metadata].map((m) => show(m.description ?? m));
  return (
    <>
      <Facts items={[["Executed", result.executed ? "yes" : "no"], ["Valid syntax", v.syntax_valid ? "yes" : "no"], ["Matches the schema", score(v.schema_score)], ["Matches the properties", score(v.properties_score)]]} />
      {result.execution_error && <><h4>Neo4j error</h4><p className="error">{result.execution_error}</p></>}
      {notes.length + result.execution_warnings.length > 0 && (
        <><h4>Notes</h4><ul>{[...new Set([...notes, ...result.execution_warnings])].map((n) => <li key={n}>{n}</li>)}</ul></>
      )}
    </>
  );
}

const Levels = ({ level, attempts, tokens }: { level: string | null; attempts: number; tokens: (number | null)[] }) => (
  <Facts items={[["Stopped at level", level], ["Attempts", attempts], ["Prompt tokens", tokens.some((t) => t !== null) ? tokens.join(" → ") : null]]} />
);

const NEEDS_QUERY = ["cypher_view", "table_view", "chart_view", "validation_view", "rescue", "cascade", "adaptive_rag", "verification"];

/** What one widget has to say about one pipeline's result. */
function WidgetResult({ type, params, run, result }: { type: string; params: Params; run: Run; result: Result }): ReactNode {
  if (result.dry_run && NEEDS_QUERY.includes(type)) return <p className="note">Only the prompt was built. To generate a query, connect an output such as Table and press Run.</p>;
  switch (type) {
    case "schema":
      return result.schema && <Code text={result.schema} />;
    case "retriever":
    case "rag_judge":
      return <Examples result={result} judged={type === "rag_judge"} />;
    case "generate":
      return (
        <>
          <Facts items={[["Technique", result.technique], ["Model", result.model], ["Prompt tokens", result.prompt_tokens], ["Time", `${run.seconds} s`]]} />
          {result.initial_cypher && <><h4>Generated query</h4><Code text={result.initial_cypher} /></>}
        </>
      );
    case "rescue":
      if (!result.rescue_attempts) return <p className="note">Not needed: the first query worked.</p>;
      return result.rescue_error_messages.map((message, i) => (
        <details key={i} open={i === 0}>
          <summary>Attempt {i + 1}</summary>
          <h4>What went wrong</h4><Code text={message} />
          <details><summary>Prompt</summary><Messages messages={result.rescue_prompts[i] ?? []} /></details>
        </details>
      ));
    case "cascade":
      return <Levels level={result.cascade_mode_level} attempts={result.cascade_mode_attempts} tokens={result.cascade_mode_prompt_tokens} />;
    case "adaptive_rag":
      return <Levels level={result.adaptive_rag_level} attempts={result.adaptive_rag_attempts} tokens={result.adaptive_rag_prompt_tokens} />;
    case "verification":
      if (result.self_verification_passed === null) return <p className="note">Skipped: the final query failed or returned nothing.</p>;
      return <><Facts items={[["Answers the question", result.self_verification_passed ? "yes" : "no"]]} /><p>{result.self_verification_reasoning}</p></>;
    case "prompt_view":
      return <Messages messages={result.prompt} />;
    case "cypher_view":
      return <Code text={result.cypher ?? ""} />;
    case "table_view":
      return result.result ? <DataTable rows={result.result} total={result.row_count ?? 0} /> : <p className="error">{result.execution_error}</p>;
    case "chart_view":
      return result.result ? <ChartResult params={params} total={result.row_count ?? 0} rows={result.result} /> : <p className="error">{result.execution_error}</p>;
    case "save_data":
    case "save_chart":
    case "save_run":
      return null;
    case "metrics_view":
      return <p className="note">Metrics need a ground truth: connect a Benchmark in place of Question.</p>;
    case "validation_view":
      return <Validation result={result} />;
    default:
      return null;
  }
}

function ChartResult({ params, total, rows }: { params: Params; total: number; rows: Row[] }) {
  const chart = useMemo(
    () => buildChart(flatten(rows), String(params.chart_type ?? "auto"), String(params.x ?? ""), String(params.y ?? "")),
    [rows, params],
  );
  return (
    <>
      <Chart chart={chart} />
      {total > rows.length && <p className="note">Drawn from the first {rows.length} of {total} rows.</p>}
    </>
  );
}

/** What one widget has to say about a benchmark, also while it runs. */
function BenchmarkResult({ type, params, run, benchmark: b }: { type: string; params: Params; run: Run; benchmark: BenchmarkRun }): ReactNode {
  const chartRows = useMemo(() => metricRows(b), [b]);
  switch (type) {
    case "metrics_view":
      return <Metrics benchmark={b} />;
    case "generate":
      return <><Facts items={[["Technique", b.summary?.technique], ["Model", b.summary?.model]]} /><Progress benchmark={b} /></>;
    case "benchmark":
      return <Progress benchmark={b} />;
    case "table_view":
      return b.rows.length > 0 && <DataTable rows={b.rows} total={b.rows.length} />;
    case "chart_view":
      return b.rows.length > 0 && <ChartResult params={params} total={0} rows={chartRows} />;
    case "save_data":
    case "save_chart":
    case "save_run":
      return null;
    default:
      return <p className="note">{run.running ? "A benchmark is running." : "This run evaluated a benchmark."} See Benchmark metrics for the results, Table for every question.</p>;
  }
}

export function Results({ type, params, run, title, stale }: { type: string; params: Params; run: Run; title: string | null; stale: boolean }) {
  let body: ReactNode;
  if (run.benchmark) body = <BenchmarkResult type={type} params={params} run={run} benchmark={run.benchmark} />;
  else if (run.running) body = <p className="note">Running…</p>;
  else if (run.error) body = <p className="error">{run.error}</p>;
  else if (run.result) body = <WidgetResult type={type} params={params} run={run} result={run.result} />;
  if (!body) return null;
  return (
    <section>
      <h3>{title ?? "Result"}</h3>
      {stale && !run.running && <p className="note">The pipeline has changed since this run.</p>}
      {body}
    </section>
  );
}
