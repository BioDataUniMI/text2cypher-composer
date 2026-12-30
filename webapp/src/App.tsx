import {
  Background, Controls, Panel, ReactFlow, useEdgesState, useNodesState, useReactFlow, type Connection, type Edge, type OnConnectEnd,
} from "@xyflow/react";
import { CircleHelp, FolderOpen, MessageCircle, Play, Save, Square, Trash2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import {
  benchmarkProgress, compile, getBenchmarks, getCatalog, getConnection, getModels, run as askOnce, startBenchmark, stopBenchmark, toGraph,
} from "./api";
import { Assistant, AssistantQuestion } from "./Assistant";
import {
  addFile, canConnect, deserialize, explainRefusal, findProblems, groupProblems, isModified, loadSource, makeEdge, makeNode, NEW, restore, restoreFiles, restoreSource, serialize,
  store, storeFiles, storeSource, TEMPLATE_NAMES, type Source, type Widgets,
} from "./canvas";
import { drawCanvas } from "./canvasImage";
import { GitHubMark, Logo } from "./brand";
import { Connection as ConnectionPanel } from "./Connection";
import { EMPTY_FORM, FineTuning } from "./FineTuning";
import { Inspector } from "./Inspector";
import { toPng } from "./png";
import { download } from "./Results";
import { saveResult } from "./save";
import { isFirstVisit, Tutorial } from "./Tutorial";
import { applyToForm } from "./tuningForm";
import { TUNING, useAssistant } from "./useAssistant";
import type { Canvas, Catalog, Models, Params, Pipeline, Run, SavedConnection, Training, TuningForm, WidgetNodeType } from "./types";
import { CanvasContext, WidgetIcon, WidgetNode, type Status } from "./WidgetNode";

const nodeTypes = { widget: WidgetNode };
const SHOWN_PROBLEMS = 4;
const DRAG_TYPE = "application/x-composer-widget";
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export default function App() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getCatalog().then(setCatalog, (e) => setError(message(e)));
  }, []);
  if (!catalog) return <p className="splash">{error ?? "Loading…"}</p>;
  return <Editor catalog={catalog} />;
}

function Editor({ catalog }: { catalog: Catalog }) {
  const widgets: Widgets = useMemo(() => new Map(catalog.widgets.map((w) => [w.type, w])), [catalog]);
  const [files, setFiles] = useState(restoreFiles);
  const [source, setSource] = useState<Source>(() => restoreSource(files));
  const [initial] = useState(() => restore(widgets) ?? loadSource(source, files, widgets));
  const [nodes, setNodes, onNodesChange] = useNodesState<WidgetNodeType>(initial.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(initial.edges);
  const [pipelines, setPipelines] = useState<Pipeline[]>([]);
  const [compiled, setCompiled] = useState("");
  const [runs, setRuns] = useState<Record<string, Run>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [compileError, setCompileError] = useState<string | null>(null);
  const [models, setModels] = useState<Models | null>(null);
  useEffect(() => {
    getModels().then(setModels, (e) => setModels({ groups: [], errors: [message(e)] }));
  }, []);
  const [connection, setConnection] = useState<SavedConnection | null>(null);
  useEffect(() => {
    getConnection().then(setConnection, (e) => setError(message(e)));
  }, []);
  const [refusal, setRefusal] = useState<string | null>(null);
  const refusalTimer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const savedContent = useRef("");
  const activeBenchmark = useRef<string | null>(null);
  const stopping = useRef(false);
  const [page, setPage] = useState<"pipelines" | "finetuning">("pipelines");
  const [form, setForm] = useState<TuningForm>(EMPTY_FORM);
  const [trainings, setTrainings] = useState<Training[]>([]);
  const [tutorial, setTutorial] = useState(isFirstVisit);
  const closeTutorial = useCallback(() => setTutorial(false), []);
  const [wide, setWide] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const { screenToFlowPosition, fitView } = useReactFlow();

  const graph = useMemo(() => toGraph({ nodes, edges }), [nodes, edges]);
  const signature = useMemo(() => JSON.stringify(graph), [graph]);
  useEffect(() => {
    let current = true;
    const timer = setTimeout(() => {
      compile(JSON.parse(signature)).then(
        (r) => {
          if (!current) return;
          setPipelines(r.pipelines);
          setCompiled(signature);
          setCompileError(null);
        },
        (e) => current && setCompileError(message(e)),
      );
    }, 200);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [signature, connection]);
  useEffect(() => {
    const timer = setTimeout(() => store({ nodes, edges }, widgets), 400);
    return () => clearTimeout(timer);
  }, [nodes, edges, widgets]);

  const typeOf = useCallback((id: string) => nodes.find((n) => n.id === id)?.data.type ?? "", [nodes]);
  const isValid = useCallback((c: Connection | Edge) => c.source !== c.target && canConnect(widgets, typeOf(c.source), typeOf(c.target)), [typeOf, widgets]);
  const connect = useCallback((c: Connection) => {
    const output = widgets.get(typeOf(c.source))!.output!;
    // an input takes one connection of each kind: a new one replaces the old
    const { multiple } = widgets.get(typeOf(c.target))!;
    const replaced = (e: Edge) => e.target === c.target && (multiple ? e.source === c.source : e.label === output);
    setEdges((all) => [...all.filter((e) => !replaced(e)), makeEdge(c.source, c.target, output)]);
  }, [setEdges, typeOf, widgets]);

  const refuse = useCallback((text: string | null) => {
    clearTimeout(refusalTimer.current);
    setRefusal(text);
    if (text) refusalTimer.current = setTimeout(() => setRefusal(null), 10000);
  }, []);
  /** A connection dropped anywhere on a widget is made if possible, or else explained. */
  const connectEnd: OnConnectEnd = useCallback((event, state) => {
    if (state.isValid || !state.fromNode) return refuse(null);
    const { clientX, clientY } = "changedTouches" in event ? event.changedTouches[0] : event;
    const under = document.elementFromPoint(clientX, clientY)?.closest<HTMLElement>(".react-flow__node")?.dataset.id;
    const other = under ?? state.toNode?.id;
    if (!other || other === state.fromNode.id) return refuse(null);
    const [source, target] = state.fromHandle?.type === "target" ? [other, state.fromNode.id] : [state.fromNode.id, other];
    if (canConnect(widgets, typeOf(source), typeOf(target))) {
      refuse(null);
      connect({ source, target, sourceHandle: null, targetHandle: null });
    } else refuse(explainRefusal(widgets, typeOf(source), typeOf(target)));
  }, [connect, refuse, typeOf, widgets]);

  const add = (type: string, position: { x: number; y: number }) => {
    const node = { ...makeNode(type, position), selected: true };
    setNodes((all) => [...all.map((n) => ({ ...n, selected: false })), node]);
  };
  const addAtCenter = (type: string) => {
    const box = document.querySelector(".canvas")!.getBoundingClientRect();
    const jitter = (nodes.length % 5) * 24;
    add(type, screenToFlowPosition({ x: box.x + box.width / 2 + jitter, y: box.y + box.height / 2 + jitter }));
  };
  const useTrained = (params: Params) => {
    const lowest = Math.max(0, ...nodes.map((n) => n.position.y + 130));
    const left = Math.min(...nodes.map((n) => n.position.x), 0);
    setNodes((all) => [...all.map((n) => ({ ...n, selected: false })), { ...makeNode("local_model", { x: left, y: lowest }, params), selected: true }]);
    setPage("pipelines");
  };
  const drop = (e: DragEvent) => {
    const type = e.dataTransfer.getData(DRAG_TYPE);
    if (!widgets.has(type)) return;
    e.preventDefault();
    add(type, screenToFlowPosition({ x: e.clientX - 32, y: e.clientY - 32 }));
  };

  useEffect(() => storeFiles(files), [files]);
  useEffect(() => storeSource(source), [source]);

  const confirmReplace = (question = "Replace it anyway?") =>
    serialize({ nodes, edges }, widgets) === savedContent.current ||
    !isModified({ nodes, edges }, loadSource(source, files, widgets), widgets) ||
    confirm(`Your changes to "${source.name}" haven't been saved. ${question}`);
  const load = (canvas: Canvas, from: Source) => {
    setSource(from);
    setNodes(canvas.nodes);
    setEdges(canvas.edges);
    setRuns({});
    setError(null);
    setTimeout(() => fitView({ padding: 0.15, maxZoom: 1 }), 50);
  };
  const openFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const canvas = deserialize(await file.text(), widgets);
      if (!confirmReplace()) return;
      const name = file.name.replace(/\.json$/i, "");
      setFiles(addFile(files, name, serialize(canvas, widgets)));
      load(canvas, { kind: "file", name });
    } catch (err) {
      setError(message(err));
    }
  };

  const choose = (value: string) => {
    const [kind, ...name] = value.split(":");
    const chosen = { kind, name: name.join(":") } as Source;
    try {
      const canvas = loadSource(chosen, files, widgets);
      if (confirmReplace()) load(canvas, chosen);
    } catch (err) {
      setError(message(err));
    }
  };
  const saveFile = () => {
    const content = serialize({ nodes, edges }, widgets);
    savedContent.current = content;
    download(`${source.name}.json`, content, "application/json");
    if (source.kind === "file") setFiles(addFile(files, source.name, content));
  };

  const clear = () => {
    if (!confirmReplace("Clear the canvas anyway?")) return;
    load({ nodes: [], edges: [] }, NEW);
    refuse(null);
  };

  const exportImage = async (format: string) => {
    try {
      const drawing = drawCanvas();
      if (format === "svg") download(`${source.name}.svg`, drawing.svg, "image/svg+xml");
      else download(`${source.name}-${format}dpi.png`, await toPng(drawing, Number(format)), "image/png");
    } catch (e) {
      setError(message(e));
    }
  };

  const ready = pipelines.filter((p) => !p.issues.length);
  const upToDate = compiled === signature;
  const save = (type: string, params: Params, run: Run, pipelineId: string) =>
    saveResult(type, params, run, captions.get(pipelineId) ?? source.name, serialize({ nodes, edges }, widgets));

  const runBenchmark = async (p: Pipeline, update: (r: Partial<Run>) => void): Promise<Partial<Run>> => {
    let state = await startBenchmark(graph, p.generate_id);
    activeBenchmark.current = state.id;
    let failures = 0;
    while (state.status === "running") {
      update({ benchmark: state, running: true });
      await new Promise((r) => setTimeout(r, 1000));
      try {
        const next = await benchmarkProgress(state.id, state.rows.length);
        state = { ...next, rows: [...state.rows, ...next.rows] };
        failures = 0;
      } catch (e) {
        if (++failures === 5) throw e;
      }
    }
    // the last rows may have arrived together with the change of status
    if (state.rows.length < state.done) state = { ...state, rows: (await benchmarkProgress(state.id, 0)).rows };
    return { benchmark: state };
  };

  const runAll = async () => {
    const large = ready.filter((p) => p.benchmark);
    if (large.length) {
      const known = await getBenchmarks().catch(() => []);
      const counts = large.map((p) => {
        const size = known.find((b) => b.name === p.benchmark!.name)?.questions ?? 0;
        return Math.min(size, p.benchmark!.limit ?? size) * p.benchmark!.k;
      });
      const answers = counts.reduce((a, b) => a + b, 0);
      if (!confirm(`This will generate at least ${answers} queries with the chosen models, which may cost money. Start?`)) return;
    }
    stopping.current = false;
    setBusy(true);
    const problems: string[] = [];
    for (const p of ready) {
      if (stopping.current) break;
      const base = { code: p.code, nodeIds: p.node_ids };
      const update = (r: Partial<Run>) => {
        const run: Run = { ...base, running: false, ...r };
        setRuns((all) => ({ ...all, [p.generate_id]: run }));
        return run;
      };
      update({ running: true });
      let run: Run;
      try {
        run = update(p.benchmark ? await runBenchmark(p, update) : await askOnce(graph, p.generate_id));
      } catch (e) {
        run = update({ error: message(e) });
      }
      activeBenchmark.current = null;
      if (run.error) continue;
      for (const node of nodes.filter((n) => p.node_ids.includes(n.id) && n.data.params.auto && widgets.get(n.data.type)!.category === "Save")) {
        await save(node.data.type, node.data.params, run, p.generate_id).catch((e) => problems.push(message(e)));
      }
    }
    if (problems.length) setError(`Not saved: ${[...new Set(problems)].join(" ")}`);
    setBusy(false);
  };
  const stop = () => {
    stopping.current = true;
    if (activeBenchmark.current) stopBenchmark(activeBenchmark.current).catch((e) => setError(message(e)));
  };

  const nameKey = JSON.stringify(nodes.filter((n) => n.data.type === "generate").map((n) => [n.id, String(n.data.params.name ?? "").trim()]));
  const captions = useMemo(() => {
    const given = new Map<string, string>(JSON.parse(nameKey));
    const names = pipelines.map((p) => given.get(p.generate_id) || p.technique);
    // pipelines with the same name are numbered
    return new Map(pipelines.map((p, i) => {
      const twins = names.filter((n) => n === names[i]).length;
      return [p.generate_id, twins > 1 ? `${names[i]} (${names.slice(0, i + 1).filter((n) => n === names[i]).length})` : names[i]];
    }));
  }, [nameKey, pipelines]);
  const assistant = useAssistant({
    catalog, nodes, graph, runs, names: captions,
    isStale: (id, r) => pipelines.find((p) => p.generate_id === id)?.code !== r.code,
    tuning: page === "finetuning" ? form : null, trainings,
    onChange: (changes) => {
      setNodes((all) => all.map((n) => {
        const mine = changes.filter((c) => c.node_id === n.id);
        return mine.length ? { ...n, data: { ...n.data, params: { ...n.data.params, ...Object.fromEntries(mine.map((c) => [c.field, c.value])) } } } : n;
      }));
      setForm((f) => applyToForm(f, changes.filter((c) => c.node_id === TUNING)));
    },
  });
  const context = useMemo(() => {
    const status = new Map<string, Status>();
    for (const [id, r] of Object.entries(runs)) {
      const stale = pipelines.find((p) => p.generate_id === id)?.code !== r.code;
      const failed = r.error || r.benchmark?.status === "failed" || (r.result && !r.result.dry_run && !r.result.executed);
      const state: Status = r.running ? "running" : stale ? "stale" : failed ? "failed" : "done";
      const covered = stale ? r.nodeIds : pipelines.find((p) => p.generate_id === id)!.node_ids;
      for (const nodeId of covered) if (status.get(nodeId) !== "running") status.set(nodeId, state);
    }
    for (const p of pipelines) for (const i of p.issues) status.set(i.node_id, "issue");
    return { widgets, status, captions };
  }, [captions, pipelines, runs, widgets]);

  const problems = useMemo(() => findProblems(nodes, pipelines, widgets), [nodes, pipelines, widgets]);
  const grouped = groupProblems(problems);
  const selected = nodes.filter((n) => n.selected);
  const node = selected.length === 1 ? selected[0] : null;

  return (
    <CanvasContext.Provider value={context}>
      <div className={`app ${page} ${node ? "inspecting" : ""} ${wide ? "wide" : ""} ${assistant.open ? "assisted" : ""}`}>
        <header className="topbar">
          <Logo />
          <h1>Text2Cypher-Composer</h1>
          <a className="github" href="https://github.com/BioDataUniMI/text2cypher-composer" target="_blank" rel="noreferrer" aria-label="GitHub repository" title="GitHub repository"><GitHubMark /></a>
          <nav className="pages">
            <button aria-current={page === "pipelines" ? "page" : undefined} onClick={() => setPage("pipelines")}>Pipelines</button>
            <button aria-current={page === "finetuning" ? "page" : undefined} onClick={() => setPage("finetuning")}>Fine-tuning</button>
          </nav>
          {page === "pipelines" && <>
          <select aria-label="Pipeline" value={`${source.kind}:${source.name}`} onChange={(e) => choose(e.target.value)}>
            {Object.keys(files).length > 0 && (
              <optgroup label="Your files">
                {Object.keys(files).reverse().map((name) => <option key={name} value={`file:${name}`}>{name}</option>)}
              </optgroup>
            )}
            {source.kind === "new" && <option value={`new:${NEW.name}`}>{NEW.name}</option>}
            <optgroup label="Examples">
              {TEMPLATE_NAMES.map((name) => <option key={name} value={`example:${name}`}>{name}</option>)}
            </optgroup>
          </select>
          <button onClick={() => fileInput.current!.click()}><FolderOpen aria-hidden />Open</button>
          <input ref={fileInput} type="file" accept=".json,application/json" hidden onChange={openFile} />
          <button onClick={saveFile}><Save aria-hidden />Save</button>
          </>}
          <span className="spacer" />
          <button aria-expanded={assistant.open} onClick={() => assistant.setOpen(!assistant.open)}><MessageCircle aria-hidden />Assistant</button>
          {page === "pipelines" && <>
          <button className="tutorial-button" aria-label="Tutorial" title="Tutorial" onClick={() => setTutorial(true)}><CircleHelp aria-hidden /><span>Tutorial</span></button>
          <ConnectionPanel saved={connection} onChange={setConnection} />
          {busy && ready.some((p) => p.benchmark) && <button onClick={stop}><Square aria-hidden />Stop</button>}
          <button className="primary" disabled={busy || !upToDate || !ready.length} onClick={runAll}>
            <Play aria-hidden />{busy ? "Running…" : ready.length > 1 ? `Run ${ready.length} pipelines` : "Run"}
          </button>
          </>}
        </header>
        {assistant.open && <Assistant {...assistant.panel} onClose={() => assistant.setOpen(false)} />}
        {assistant.question && !tutorial && <AssistantQuestion question={assistant.question} {...assistant.answers} />}
        {tutorial && <Tutorial onClose={closeTutorial} />}
        {page === "finetuning" ? <FineTuning form={form} setForm={setForm} trainings={trainings} setTrainings={setTrainings} onUse={useTrained} /> : <>
        <nav className="toolbox" aria-label="Widgets">
          {catalog.categories.map((category) => (
            <section key={category}>
              <h2>{category}</h2>
              {catalog.widgets.filter((w) => w.category === category).map((w) => (
                <button key={w.type} title={w.description} draggable onClick={() => addAtCenter(w.type)}
                  onDragStart={(e) => e.dataTransfer.setData(DRAG_TYPE, w.type)}>
                  <WidgetIcon type={w.type} category={category} />{w.label}
                </button>
              ))}
            </section>
          ))}
          <p className="credit">Inspired by <a href="https://orangedatamining.com/" target="_blank" rel="noreferrer">Orange Data Mining</a>, by the University of Ljubljana</p>
        </nav>
        <main className="canvas" onDragOver={(e) => e.preventDefault()} onDrop={drop}>
          {(error ?? compileError) && <p className="banner" role="alert">{error ?? compileError}{error && <button className="small" onClick={() => setError(null)}>Close</button>}</p>}
          <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} onNodesChange={onNodesChange} onEdgesChange={onEdgesChange}
            onConnect={connect} onConnectEnd={connectEnd} autoPanOnConnect={false} isValidConnection={isValid} connectionRadius={40} deleteKeyCode={["Delete", "Backspace"]}
            fitView fitViewOptions={{ padding: 0.15, maxZoom: 1 }} minZoom={0.3}>
            <Background />
            <Controls showInteractive={false} />
            {nodes.length > 0 && (
              <Panel position="top-right" className="canvas-actions">
                <button disabled={busy} title="Remove all widgets and connections" onClick={clear}><Trash2 aria-hidden />Clear all</button>
                <select aria-label="Export the canvas as an image" value="" onChange={(e) => exportImage(e.target.value)}>
                  <option value="" disabled>Export image</option>
                  <option value="svg">SVG</option>
                  {[200, 300, 400].map((dpi) => <option key={dpi} value={dpi}>PNG, {dpi} dpi</option>)}
                </select>
              </Panel>
            )}
          </ReactFlow>
          {(refusal || problems.length > 0) && (
            <div className="problems">
              <div role="status">{refusal && <p><strong>Not connected.</strong> {refusal}</p>}</div>
              {problems.length > 0 && (
                <ul aria-label="To fix">
                  {grouped.slice(0, SHOWN_PROBLEMS).map((p) => (
                    <li key={p.message}>
                      <button onClick={() => setNodes((all) => all.map((n) => ({ ...n, selected: n.id === p.nodeIds[0] })))}><strong>{p.labels}:</strong> {p.message}</button>
                    </li>
                  ))}
                  {grouped.length > SHOWN_PROBLEMS && <li className="more">and {grouped.length - SHOWN_PROBLEMS} more</li>}
                </ul>
              )}
            </div>
          )}
          {!nodes.length && <p className="empty">Drag widgets here, or choose a pipeline from the list above.</p>}
        </main>
        {node ? (
          <Inspector key={node.id} node={node} widget={widgets.get(node.data.type)!} catalog={catalog} models={models} connection={connection} problems={problems} pipelines={pipelines} runs={runs}
            names={context.captions} wide={wide} onWide={setWide}
            onChange={(params) => setNodes((all) => all.map((n) => (n.id === node.id ? { ...n, data: { ...n.data, params } } : n)))}
            onSave={(run, id) => save(node.data.type, node.data.params, run, id)}
            onDelete={() => {
              setNodes((all) => all.filter((n) => n.id !== node.id));
              setEdges((all) => all.filter((e) => e.source !== node.id && e.target !== node.id));
            }} />
        ) : (
          <aside className="inspector"><p className="note">Select a widget to change its settings and see its results.</p></aside>
        )}
        </>}
      </div>
    </CanvasContext.Provider>
  );
}
