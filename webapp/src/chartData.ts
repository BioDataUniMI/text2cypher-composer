/** Chooses and prepares a chart from query rows. Pure functions: nothing here renders. */
import type { Row } from "./types";

export type Kind = "number" | "time" | "category" | "other";
export type ChartType = "number" | "bar" | "line" | "scatter" | "histogram";

export interface Column {
  name: string;
  kind: Kind;
  distinct: number;
}

export interface Point {
  label: string;
  x: number;
  y: number;
}

export type Chart =
  | { type: "number"; values: { label: string; value: number }[] }
  | { type: "bar"; x: string; y: string; points: Point[]; total: number }
  | { type: "line"; x: string; y: string; points: Point[]; time: boolean }
  | { type: "scatter"; x: string; y: string; points: Point[] }
  | { type: "histogram"; y: string; bins: { from: number; to: number; count: number }[] }
  | { type: "none"; reason: string };

export const MAX_BARS = 30;
export const COUNT = "Number of rows";

/** Shorten labels to `max` characters, dropping the words they all start with before their ends. */
export function shorten(labels: string[], max: number): string[] {
  const clip = (text: string) => (text.length > max ? `${text.slice(0, max - 1)}…` : text);
  if (labels.length < 2 || labels.every((l) => l.length <= max)) return labels.map(clip);
  let shared = 0;
  while (shared < labels[0].length && labels.every((l) => l[shared] === labels[0][shared])) shared++;
  while (shared > 0 && !/[\s\-_:/.]/.test(labels[0][shared - 1])) shared--;
  return labels.map((l) => clip(shared > 0 ? `…${l.slice(shared)}` : l));
}

const isObject = (v: unknown): v is Row => typeof v === "object" && v !== null && !Array.isArray(v);

/** Expand returned nodes and maps into one column per property. */
export function flatten(rows: Row[]): Row[] {
  return rows.map((row) =>
    Object.fromEntries(
      Object.entries(row).flatMap(([key, value]) =>
        isObject(value) ? Object.entries(value).map(([k, v]) => [`${key}.${k}`, v]) : [[key, value]],
      ),
    ),
  );
}

export function columnNames(rows: Row[]): string[] {
  return [...new Set(rows.flatMap((r) => Object.keys(r)))];
}

const ISO_DATE = /^\d{4}-\d{2}(-\d{2}([T ]\d{2}:\d{2}.*)?)?$/;
const isYear = (v: unknown) => Number.isInteger(v) && (v as number) >= 1000 && (v as number) <= 2999;
const last = (name: string) => name.split(".").at(-1)!;

/** Neo4j writes nanoseconds and a zone name that Date can't parse. */
const parseDate = (v: string) => Date.parse(v.replace(/(\.\d{3})\d+/, "$1").replace(/\[.*\]$/, ""));

export function describeColumns(rows: Row[]): Column[] {
  return columnNames(rows).map((name) => {
    const values = rows.map((r) => r[name]).filter((v) => v !== null && v !== undefined);
    const every = (test: (v: unknown) => boolean) => values.length > 0 && values.every(test);
    let kind: Kind = "other";
    if (every((v) => typeof v === "number")) {
      if (/(^|_)(year|anno)$/i.test(last(name)) && every(isYear)) kind = "time";
      // identifiers are numbers nobody wants to see plotted
      else kind = /(^id|_id|Id|ID)$/.test(last(name)) ? "category" : "number";
    } else if (every((v) => typeof v === "string" && ISO_DATE.test(v) && !Number.isNaN(parseDate(v)))) kind = "time";
    else if (every((v) => typeof v === "string" || typeof v === "boolean" || typeof v === "number")) kind = "category";
    return { name, kind, distinct: new Set(values).size };
  });
}

const toNumber = (v: unknown): number => {
  if (typeof v === "number") return v;
  return typeof v === "string" && ISO_DATE.test(v) ? parseDate(v) : NaN;
};

function points(rows: Row[], x: string, y: string, numericX: boolean): Point[] {
  return rows
    .map((r) => ({ label: String(r[x] ?? "(empty)"), x: numericX ? toNumber(r[x]) : 0, y: typeof r[y] === "number" ? (r[y] as number) : NaN }))
    .filter((p) => Number.isFinite(p.y) && Number.isFinite(p.x));
}

function bar(rows: Row[], x: string, y: string): Chart {
  let all: Point[];
  if (y === COUNT) {
    const counts = new Map<string, number>();
    for (const r of rows) {
      const label = String(r[x] ?? "(empty)");
      counts.set(label, (counts.get(label) ?? 0) + 1);
    }
    all = [...counts].map(([label, count]) => ({ label, x: 0, y: count }));
  } else all = points(rows, x, y, false);
  if (!all.length) return { type: "none", reason: `${y} has no numbers to plot.` };
  all.sort((a, b) => b.y - a.y);
  return { type: "bar", x, y, points: all.slice(0, MAX_BARS), total: all.length };
}

function line(rows: Row[], x: string, y: string): Chart {
  const data = points(rows, x, y, true).sort((a, b) => a.x - b.x);
  if (data.length < 2) return { type: "none", reason: `${x} and ${y} don't have enough dates or numbers for a line.` };
  return { type: "line", x, y, points: data, time: rows.some((r) => typeof r[x] === "string") };
}

function scatter(rows: Row[], x: string, y: string): Chart {
  const data = rows
    .filter((r) => typeof r[x] === "number" && typeof r[y] === "number")
    .map((r) => ({ label: rowLabel(r, x, y), x: r[x] as number, y: r[y] as number }));
  return data.length ? { type: "scatter", x, y, points: data } : { type: "none", reason: `${x} and ${y} must both be numbers.` };
}

/** What a scatter point stands for: the row's first text value. */
function rowLabel(row: Row, x: string, y: string): string {
  const found = Object.entries(row).find(([k, v]) => k !== x && k !== y && typeof v === "string");
  return found ? (found[1] as string) : "";
}

export function niceStep(range: number, count: number): number {
  const raw = range / count || 1;
  const power = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw * 0.999)!;
}

function histogram(rows: Row[], y: string): Chart {
  const values = rows.map((r) => r[y]).filter((v): v is number => typeof v === "number");
  if (!values.length) return { type: "none", reason: `${y} has no numbers to plot.` };
  const min = values.reduce((a, b) => Math.min(a, b));
  const max = values.reduce((a, b) => Math.max(a, b));
  let step = niceStep(max - min, Math.min(20, Math.ceil(Math.sqrt(values.length))));
  if (values.every(Number.isInteger)) step = Math.max(1, step);
  const start = Math.floor(min / step);
  const bins = Array.from({ length: Math.floor(max / step) - start + 1 }, (_, i) => ({
    from: (start + i) * step,
    to: (start + i + 1) * step,
    count: 0,
  }));
  for (const v of values) bins[Math.min(bins.length - 1, Math.floor(v / step) - start)].count++;
  return { type: "histogram", y, bins };
}

function numbers(rows: Row[], columns: Column[]): Chart {
  const values = columns.filter((c) => c.kind === "number").map((c) => ({ label: c.name, value: rows[0][c.name] as number }));
  return values.length ? { type: "number", values: values.slice(0, 6) } : { type: "none", reason: "The first row has no numbers." };
}

function automatic(rows: Row[], columns: Column[]): Chart {
  const measures = columns.filter((c) => c.kind === "number");
  const categories = columns.filter((c) => c.kind === "category");
  const unique = (c: Column) => c.distinct === rows.length;
  if (rows.length === 1) {
    return measures.length ? numbers(rows, columns) : { type: "none", reason: "A single row without numbers is best read as a table." };
  }
  if (measures.length) {
    const time = columns.find((c) => c.kind === "time" && unique(c));
    if (time) return line(rows, time.name, measures[0].name);
    const label = categories.find(unique);
    // with many labels, how two measures relate says more than a truncated ranking
    if (measures.length >= 2 && rows.length > MAX_BARS) return scatter(rows, measures[0].name, measures[1].name);
    if (label && rows.length <= MAX_BARS) return bar(rows, label.name, measures[0].name);
    if (rows.length > 10) return histogram(rows, measures[0].name);
    if (measures.length >= 2) return scatter(rows, measures[0].name, measures[1].name);
    if (label) return bar(rows, label.name, measures[0].name);
  }
  const repeated = categories.find((c) => c.distinct > 1 && c.distinct < rows.length);
  if (repeated) return bar(rows, repeated.name, COUNT);
  return { type: "none", reason: "These rows have nothing to compare in a chart. Use the Table widget, or pick a type yourself." };
}

/** Build the chart: `type` "auto" chooses it, otherwise empty `x`/`y` get a sensible column. */
export function buildChart(rows: Row[], type: string, x = "", y = ""): Chart {
  if (!rows.length) return { type: "none", reason: "The query returned no rows." };
  const columns = describeColumns(rows);
  if (type === "auto") return automatic(rows, columns);
  if (type === "number") return numbers(rows, columns);

  const names = columns.map((c) => c.name);
  const measures = columns.filter((c) => c.kind === "number").map((c) => c.name);
  const chosenX = names.includes(x) ? x : "";
  const chosenY = names.includes(y) ? y : "";
  if (type === "histogram") {
    const column = chosenY || measures[0];
    return column ? histogram(rows, column) : { type: "none", reason: "There are no numeric columns." };
  }
  if (type === "bar") {
    const label = chosenX || columns.find((c) => c.kind !== "number")?.name || names[0];
    return bar(rows, label, chosenY || measures.find((m) => m !== label) || COUNT);
  }
  const first = chosenX || (type === "line" && columns.find((c) => c.kind === "time")?.name) || measures.find((m) => m !== chosenY);
  const second = chosenY || measures.find((m) => m !== first);
  if (!first || !second) return { type: "none", reason: `A ${type} chart needs two numeric columns.` };
  return type === "line" ? line(rows, first, second) : scatter(rows, first, second);
}
