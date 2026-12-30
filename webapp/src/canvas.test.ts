import { beforeEach, expect, test, vi } from "vitest";
import {
  addFile, canConnect, deserialize, explainRefusal, findProblems, groupProblems, isModified, loadSource, makeEdge, makeNode, NEW, restore, restoreFiles, restoreSource, serialize,
  store, storeFiles, storeSource, TEMPLATE_NAMES, type Widgets,
} from "./canvas";
import type { Field, Pipeline, Widget } from "./types";

const widget = (type: string, output: string | null, required: string[] = [], optional: string[] = [], fields: Partial<Field>[] = []) =>
  [type, { type, output, required, optional, fields, label: type, category: "", description: "", multiple: false } as Widget] as const;

const widgets: Widgets = new Map([
  widget("question", "question"),
  widget("model", "model"),
  widget("benchmark", "question"),
  widget("neo4j", "database", [], [], [{ name: "uri", kind: "text" }, { name: "password", kind: "password", private: true }]),
  widget("dataset", "dataset"),
  widget("schema", "schema", ["database"]),
  widget("retriever", "examples", ["dataset"]),
  widget("rag_judge", "examples", ["examples"], ["model"]),
  widget("generate", "result", ["question", "database", "model"], ["schema", "examples"]),
  widget("rescue", "result", ["result"]),
  ...["cypher_view", "table_view", "chart_view", "compare", "metrics_view", "save_data"].map((t) => widget(t, null, ["result"])),
]);

beforeEach(() => {
  const data = new Map<string, string>();
  vi.stubGlobal("localStorage", { getItem: (k: string) => data.get(k) ?? null, setItem: (k: string, v: string) => data.set(k, v) });
});

const canvas = () => ({
  nodes: [makeNode("neo4j", { x: 1, y: 2 }, { uri: "bolt://x", password: "s3cret" }, "db"), makeNode("schema", { x: 3, y: 4 }, {}, "s")],
  edges: [makeEdge("db", "s", "database")],
});

test("connections follow the widgets' inputs and outputs", () => {
  expect(canConnect(widgets, "neo4j", "schema")).toBe(true);
  expect(canConnect(widgets, "model", "rag_judge")).toBe(true);
  expect(canConnect(widgets, "question", "schema")).toBe(false);
  expect(canConnect(widgets, "table_view", "generate")).toBe(false);
  expect(canConnect(widgets, "", "generate")).toBe(false);
});

test("a refused connection says why", () => {
  expect(explainRefusal(widgets, "generate", "model")).toBe("Connect them the other way round, from model to generate.");
  expect(explainRefusal(widgets, "question", "neo4j")).toContain("Nothing can be connected into neo4j");
  expect(explainRefusal(widgets, "question", "schema")).toBe("question can't be connected to schema, which only takes: database.");
  expect(explainRefusal(widgets, "table_view", "generate")).not.toContain("null");
});

test("problems are listed once per widget, and unused widgets are pointed out", () => {
  const nodes = ["db", "s", "spare"].map((id) => makeNode("schema", { x: 0, y: 0 }, {}, id));
  const pipeline = { node_ids: ["db", "s"], issues: [{ node_id: "s", message: "Broken." }] } as unknown as Pipeline;
  expect(findProblems(nodes, [pipeline, pipeline], widgets).map((p) => [p.nodeId, p.message])).toEqual([
    ["s", "Broken."], ["spare", "Not connected to a pipeline, so it isn't used."],
  ]);
  expect(findProblems(nodes, [], widgets)).toEqual([]);
  const same = (nodeId: string) => ({ nodeId, label: nodeId, message: "m" });
  expect(groupProblems([same("a"), same("b")])).toEqual([{ nodeIds: ["a", "b"], labels: "a, b", message: "m" }]);
});

test("a saved pipeline opens the same, without its password", () => {
  const text = serialize(canvas(), widgets);
  expect(text).not.toContain("s3cret");
  const opened = deserialize(text, widgets);
  expect(opened.nodes.map((n) => [n.id, n.data.type, n.position])).toEqual([["db", "neo4j", { x: 1, y: 2 }], ["s", "schema", { x: 3, y: 4 }]]);
  expect(opened.nodes[0].data.params).toEqual({ uri: "bolt://x" });
  expect(opened.edges).toEqual(canvas().edges);
});

test("browser storage never holds the password", () => {
  store(canvas(), widgets);
  expect(localStorage.getItem("text2cypher-composer.pipeline")).not.toContain("s3cret");
  expect(restore(widgets)?.nodes).toHaveLength(2);
});

test("files that aren't pipelines are refused, invalid connections dropped", () => {
  for (const text of ["not json", "{}", "null", '{"version":2,"nodes":[],"edges":[]}']) {
    expect(() => deserialize(text, widgets)).toThrow("isn't a saved pipeline");
  }
  expect(() => deserialize('{"version":1,"nodes":[{"id":"a","type":"gone"}],"edges":[]}', widgets)).toThrow("unknown widget: gone");
  const data = JSON.parse(serialize(canvas(), widgets));
  data.edges.push({ source: "s", target: "db" }, { source: "gone", target: "s" });
  expect(deserialize(JSON.stringify(data), widgets).edges).toHaveLength(1);
});

test("private settings written into a file by hand are ignored", () => {
  const data = JSON.parse(serialize(canvas(), widgets));
  data.nodes[0].params.password = "planted";
  expect(deserialize(JSON.stringify(data), widgets).nodes[0].data.params).toEqual({ uri: "bolt://x" });
});

test("the examples only use valid connections", () => {
  for (const name of TEMPLATE_NAMES) {
    const { nodes, edges } = loadSource({ kind: "example", name }, {}, widgets);
    const type = (id: string) => nodes.find((n) => n.id === id)!.data.type;
    for (const e of edges) expect(canConnect(widgets, type(e.source), type(e.target)), `${name}: ${e.id}`).toBe(true);
  }
});

test("opened files are listed once, latest last, up to a limit", () => {
  let files = addFile(addFile(addFile({}, "a", "1"), "b", "2"), "a", "3");
  expect(Object.entries(files)).toEqual([["b", "2"], ["a", "3"]]);
  for (let i = 0; i < 30; i++) files = addFile(files, `file ${i}`, "");
  expect(Object.keys(files)).toHaveLength(20);
  storeFiles(files);
  expect(restoreFiles()).toEqual(files);
});

test("the current pipeline is remembered while its file is listed", () => {
  storeSource({ kind: "file", name: "a" });
  expect(restoreSource({ a: "" })).toEqual({ kind: "file", name: "a" });
  expect(restoreSource({})).toEqual({ kind: "example", name: TEMPLATE_NAMES[0] });
});

test("a cleared canvas stays empty when the page is reloaded, and isn't a change to save", () => {
  storeSource(NEW);
  store({ nodes: [], edges: [] }, widgets);
  const source = restoreSource({ a: "" });
  expect(source).toEqual(NEW);
  expect(restore(widgets)).toEqual({ nodes: [], edges: [] });
  expect(isModified({ nodes: [], edges: [] }, loadSource(source, {}, widgets), widgets)).toBe(false);
  expect(isModified(canvas(), loadSource(source, {}, widgets), widgets)).toBe(true);
});

test("damaged browser storage is ignored", () => {
  for (const key of ["pipeline", "files", "source"]) localStorage.setItem(`text2cypher-composer.${key}`, "{broken");
  expect(restore(widgets)).toBeNull();
  expect(restoreSource(restoreFiles()).kind).toBe("example");
});

test("settings and connections count as changes, positions and passwords don't", () => {
  const moved = canvas();
  moved.nodes[0].position = { x: 99, y: 99 };
  moved.nodes[0].data.params.password = "other";
  expect(isModified(moved, canvas(), widgets)).toBe(false);
  expect(isModified({ ...canvas(), edges: [] }, canvas(), widgets)).toBe(true);
  const edited = canvas();
  edited.nodes[0].data.params.uri = "bolt://y";
  expect(isModified(edited, canvas(), widgets)).toBe(true);
});
