import { MarkerType, type Edge } from "@xyflow/react";
import { toGraph } from "./api";
import type { Canvas, Params, Widget, WidgetNodeType } from "./types";

export type Widgets = Map<string, Widget>;

const STORAGE_KEY = "text2cypher-composer.pipeline";

export function makeNode(type: string, position: { x: number; y: number }, params: Params = {}, id?: string): WidgetNodeType {
  return { id: id ?? `${type}-${crypto.randomUUID().slice(0, 8)}`, type: "widget", position, data: { type, params } };
}

export function makeEdge(source: string, target: string, label: string): Edge {
  return { id: `${source}>${target}`, source, target, label, markerEnd: { type: MarkerType.ArrowClosed } };
}

export function canConnect(widgets: Widgets, sourceType: string, targetType: string): boolean {
  const output = widgets.get(sourceType)?.output;
  const target = widgets.get(targetType);
  return !!output && !!target && [...target.required, ...target.optional].includes(output);
}

/** The pipeline as saved to disk or browser storage: never with secrets in it. */
export function serialize({ nodes, edges }: Canvas, widgets: Widgets): string {
  const saved = nodes.map((n) => {
    const secrets = widgets.get(n.data.type)?.fields.filter((f) => f.private).map((f) => f.name) ?? [];
    const params = Object.fromEntries(Object.entries(n.data.params).filter(([k]) => !secrets.includes(k)));
    return { id: n.id, type: n.data.type, position: n.position, params };
  });
  return JSON.stringify({ version: 1, nodes: saved, edges: edges.map(({ source, target }) => ({ source, target })) }, null, 2);
}

export function deserialize(text: string, widgets: Widgets): Canvas {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error("This file isn't a saved pipeline.");
  }
  if (data?.version !== 1 || !Array.isArray(data.nodes) || !Array.isArray(data.edges)) {
    throw new Error("This file isn't a saved pipeline.");
  }
  const nodes: WidgetNodeType[] = data.nodes.map((n: any) => {
    const widget = widgets.get(n?.type);
    if (!widget) throw new Error(`This pipeline uses an unknown widget: ${n?.type}.`);
    // a file from someone else can't make private choices, such as running a model's code
    const hidden = widget.fields.filter((f) => f.private).map((f) => f.name);
    const params = Object.fromEntries(Object.entries(n.params ?? {}).filter(([k]) => !hidden.includes(k)));
    return makeNode(n.type, { x: Number(n.position?.x) || 0, y: Number(n.position?.y) || 0 }, params, String(n.id));
  });
  const types = new Map(nodes.map((n) => [n.id, n.data.type]));
  const edges = data.edges
    .filter((e: any) => canConnect(widgets, types.get(e?.source) ?? "", types.get(e?.target) ?? ""))
    .map((e: any) => makeEdge(e.source, e.target, widgets.get(types.get(e.source)!)!.output!));
  return { nodes, edges };
}

export function store(canvas: Canvas, widgets: Widgets): void {
  localStorage.setItem(STORAGE_KEY, serialize(canvas, widgets));
}

export function restore(widgets: Widgets): Canvas | null {
  const text = localStorage.getItem(STORAGE_KEY);
  if (!text) return null;
  try {
    return deserialize(text, widgets);
  } catch {
    return null;
  }
}

/** Where the pipeline on the canvas came from: a built-in example, or a file the user opened. */
export interface Source {
  kind: "example" | "file";
  name: string;
}

const FILES_KEY = "text2cypher-composer.files";
const SOURCE_KEY = "text2cypher-composer.source";
const MAX_FILES = 20;

function read<T>(key: string, fallback: T): T {
  try {
    return JSON.parse(localStorage.getItem(key) ?? "null") ?? fallback;
  } catch {
    return fallback;
  }
}

/** Opened files by name, with their (secret-free) content, oldest first. */
export type Files = Record<string, string>;
export const restoreFiles = (): Files => read(FILES_KEY, {});
export const storeFiles = (files: Files) => localStorage.setItem(FILES_KEY, JSON.stringify(files));

export function addFile(files: Files, name: string, content: string): Files {
  const others = Object.entries(files).filter(([n]) => n !== name);
  return Object.fromEntries([...others, [name, content]].slice(-MAX_FILES));
}

export function restoreSource(files: Files): Source {
  const source = read<Source | null>(SOURCE_KEY, null);
  const known = source && (source.kind === "file" ? source.name in files : source.name in TEMPLATES);
  return known ? source : { kind: "example", name: TEMPLATE_NAMES[0] };
}
export const storeSource = (source: Source) => localStorage.setItem(SOURCE_KEY, JSON.stringify(source));

export const loadSource = (source: Source, files: Files, widgets: Widgets): Canvas =>
  source.kind === "file" ? deserialize(files[source.name], widgets) : fromTemplate(source.name, widgets);

/** Whether switching pipeline would lose something. Moving widgets around doesn't count. */
export function isModified(canvas: Canvas, original: Canvas, widgets: Widgets): boolean {
  const content = (c: Canvas) => JSON.stringify(toGraph(deserialize(serialize(c, widgets), widgets)));
  return content(canvas) !== content(original);
}

type Template = { nodes: Record<string, [type: string, x: number, y: number, params?: Params]>; edges: [string, string][] };

const TEMPLATES: Record<string, Template> = {
  "Schema with rescue": {
    nodes: {
      question: ["question", 0, 0],
      model: ["model", 0, 140],
      neo4j: ["neo4j", 0, 300],
      schema: ["schema", 190, 300],
      generate: ["generate", 390, 140],
      rescue: ["rescue", 570, 140],
      cypher: ["cypher_view", 760, 0],
      table: ["table_view", 760, 140],
      chart: ["chart_view", 760, 280],
    },
    edges: [
      ["question", "generate"], ["model", "generate"], ["neo4j", "generate"], ["neo4j", "schema"],
      ["schema", "generate"], ["generate", "rescue"], ["rescue", "cypher"], ["rescue", "table"], ["rescue", "chart"],
    ],
  },
  "Schema and judged examples": {
    nodes: {
      question: ["question", 0, 0],
      model: ["model", 0, 130],
      neo4j: ["neo4j", 0, 260],
      dataset: ["dataset", 0, 410],
      schema: ["schema", 200, 260],
      retriever: ["retriever", 200, 410],
      judge: ["rag_judge", 370, 410, { rag_judge_n_retrieve: 10, rag_judge_max_keep: 3 }],
      generate: ["generate", 520, 130],
      cypher: ["cypher_view", 720, 0],
      table: ["table_view", 720, 130],
      chart: ["chart_view", 720, 260],
    },
    edges: [
      ["question", "generate"], ["model", "generate"], ["neo4j", "generate"], ["neo4j", "schema"], ["schema", "generate"],
      ["dataset", "retriever"], ["retriever", "judge"], ["judge", "generate"],
      ["generate", "cypher"], ["generate", "table"], ["generate", "chart"],
    ],
  },
  "Benchmark": {
    nodes: {
      benchmark: ["benchmark", 0, 0],
      model: ["model", 0, 140],
      neo4j: ["neo4j", 0, 280],
      schema: ["schema", 200, 280],
      generate: ["generate", 400, 140],
      metrics: ["metrics_view", 600, 0],
      table: ["table_view", 600, 140],
      save: ["save_data", 600, 280, { format: "xlsx" }],
    },
    edges: [
      ["benchmark", "generate"], ["model", "generate"], ["neo4j", "generate"], ["neo4j", "schema"], ["schema", "generate"],
      ["generate", "metrics"], ["generate", "table"], ["generate", "save"],
    ],
  },
  "Vanilla vs Schema": {
    nodes: {
      question: ["question", 0, 0],
      model: ["model", 0, 150],
      neo4j: ["neo4j", 0, 300],
      schema: ["schema", 210, 300],
      vanilla: ["generate", 420, 40],
      withSchema: ["generate", 420, 300],
      table1: ["table_view", 640, 0],
      compare: ["compare", 640, 170],
      table2: ["table_view", 640, 340],
    },
    edges: [
      ["question", "vanilla"], ["model", "vanilla"], ["neo4j", "vanilla"],
      ["question", "withSchema"], ["model", "withSchema"], ["neo4j", "withSchema"], ["neo4j", "schema"], ["schema", "withSchema"],
      ["vanilla", "table1"], ["withSchema", "table2"], ["vanilla", "compare"], ["withSchema", "compare"],
    ],
  },
};

export const TEMPLATE_NAMES = Object.keys(TEMPLATES);

export function fromTemplate(name: string, widgets: Widgets): Canvas {
  const { nodes, edges } = TEMPLATES[name];
  return {
    nodes: Object.entries(nodes).map(([id, [type, x, y, params]]) => makeNode(type, { x, y }, params, id)),
    edges: edges.map(([s, t]) => makeEdge(s, t, widgets.get(nodes[s][0])!.output!)),
  };
}
