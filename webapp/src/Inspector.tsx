import { Download, Maximize2, Minimize2, Trash2 } from "lucide-react";
import { useEffect, useId, useState } from "react";
import { getEndpointModels } from "./api";
import { BenchmarkPicker } from "./Benchmark";
import type { Problem } from "./canvas";
import { columnNames, flatten } from "./chartData";
import { Compare } from "./Compare";
import { metricRows } from "./metrics";
import { CopyButton, Results } from "./Results";
import type { Catalog, Field, Models, Params, Pipeline, Run, SavedConnection, Widget, WidgetNodeType } from "./types";
import { WidgetIcon } from "./WidgetNode";

const API_KEY_FOR: [prefix: string, key: string][] = [
  ["claude", "ANTHROPIC_API_KEY"], ["gemini", "GOOGLE_API_KEY"], ["deepseek", "DEEPSEEK_API_KEY"], ["", "OPENAI_API_KEY"],
];

function ModelSelect({ id, value, models, fallback, onChange }: { id: string; value: string; models: Models | null; fallback: string[]; onChange: (v: string) => void }) {
  const groups = models?.groups.length ? models.groups : [{ label: "Common models", models: fallback }];
  const listed = groups.some((g) => g.models.includes(value));
  return (
    <>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
        {!listed && <option value={value}>{value}{models?.groups.length ? " (not in the list)" : ""}</option>}
        {groups.map((g) => <optgroup key={g.label} label={g.label}>{g.models.map((m) => <option key={m}>{m}</option>)}</optgroup>)}
      </select>
      {!models && <p className="note">Loading the available models…</p>}
      {models?.errors.map((e) => <p className="warning" key={e}>{e}</p>)}
    </>
  );
}

/** A menu of what the server offers, or a text box when it can't tell. */
function EndpointModel({ id, value, baseUrl, apiKey, onChange }: { id: string; value: string; baseUrl: string; apiKey: string; onChange: (v: string) => void }) {
  const [found, setFound] = useState<{ models: string[]; error: string | null } | null>(null);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let current = true;
    setFound(null);
    const timer = setTimeout(() => {
      getEndpointModels(baseUrl, apiKey).then((r) => current && setFound(r), (e) => current && setFound({ models: [], error: String(e.message) }));
    }, 500);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [baseUrl, apiKey, attempt]);
  return (
    <>
      {found?.models.length ? (
        <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
          {!found.models.includes(value) && <option value={value}>{value ? `${value} (not in the list)` : "Choose a model"}</option>}
          {found.models.map((m) => <option key={m}>{m}</option>)}
        </select>
      ) : (
        <input id={id} type="text" value={value} placeholder="llama3.1:8b" autoComplete="off" spellCheck={false} onChange={(e) => onChange(e.target.value)} />
      )}
      {!found && <p className="note">Asking the server for its models…</p>}
      {found && !found.models.length && (
        <p className="warning">{found.error ?? "The server has no models yet."} <button className="small" onClick={() => setAttempt(attempt + 1)}>Try again</button></p>
      )}
    </>
  );
}

function FieldInput({ field, value, columns, models, params, onChange }: { field: Field; params: Params; value: unknown; columns: string[]; models: Models | null; onChange: (v: unknown) => void }) {
  const id = useId();
  if (field.kind === "boolean") {
    return (
      <div>
        <label className="check"><input type="checkbox" checked={!!value} onChange={(e) => onChange(e.target.checked)} />{field.label}</label>
        {field.help && <p className="note">{field.help}</p>}
      </div>
    );
  }
  if (field.kind === "multiselect") {
    const chosen = (value as string[]) ?? [];
    return (
      <fieldset>
        <legend>{field.label}</legend>
        {field.options!.map((o) => (
          <label className="check" key={o}>
            <input type="checkbox" checked={chosen.includes(o)}
              onChange={(e) => onChange(field.options!.filter((x) => (x === o ? e.target.checked : chosen.includes(x))))} />
            {o}
          </label>
        ))}
      </fieldset>
    );
  }
  const text = value === null || value === undefined ? "" : String(value);
  return (
    <div className="field">
      <label htmlFor={id}>{field.label}</label>
      {field.kind === "textarea" ? (
        <textarea id={id} rows={3} value={text} placeholder={field.placeholder} onChange={(e) => onChange(e.target.value)} />
      ) : field.kind === "model" ? (
        <ModelSelect id={id} value={text} models={models} fallback={field.options ?? []} onChange={onChange} />
      ) : field.kind === "benchmark" ? (
        <BenchmarkPicker id={id} value={text} onChange={onChange} />
      ) : field.kind === "endpoint_model" ? (
        <EndpointModel id={id} value={text} baseUrl={String(params.base_url ?? "http://localhost:11434/v1")} apiKey={String(params.api_key ?? "")} onChange={onChange} />
      ) : field.kind === "select" || field.kind === "column" ? (
        <select id={id} value={text} onChange={(e) => onChange(e.target.value)}>
          {field.kind === "column" && <option value="">Automatic</option>}
          {field.kind === "column" && text && !columns.includes(text) && <option value={text}>{text} (not in the result)</option>}
          {(field.options ?? columns).map((o) => <option key={o}>{o}</option>)}
        </select>
      ) : (
        <input id={id} type={field.kind} value={text} placeholder={field.placeholder} min={field.min} max={field.max}
          step={field.step ?? (field.kind === "number" ? 1 : undefined)} 
          autoComplete="off" spellCheck={false}
          onChange={(e) => onChange(field.kind === "number" ? (e.target.value === "" ? null : e.target.valueAsNumber) : e.target.value)} />
      )}
      {field.help && <p className="note">{field.help}</p>}
    </div>
  );
}

function SaveButton({ save }: { save: () => Promise<string> }) {
  const [outcome, setOutcome] = useState<{ file?: string; error?: string }>({});
  const click = () => save().then((file) => setOutcome({ file }), (e) => setOutcome({ error: e instanceof Error ? e.message : String(e) }));
  return (
    <div>
      <button onClick={click}><Download aria-hidden />Save now</button>
      {outcome.file && <p className="note">Saved {outcome.file} in your browser's downloads.</p>}
      {outcome.error && <p className="error">{outcome.error}</p>}
    </div>
  );
}

interface Props {
  node: WidgetNodeType;
  widget: Widget;
  catalog: Catalog;
  models: Models | null;
  connection: SavedConnection | null;
  problems: Problem[];
  pipelines: Pipeline[];
  runs: Record<string, Run>;
  names: Map<string, string>;
  wide: boolean;
  onWide: (wide: boolean) => void;
  onChange: (params: Params) => void;
  onDelete: () => void;
  onSave: (run: Run, pipelineId: string) => Promise<string>;
}

export function Inspector({ node, widget, catalog, models, connection, problems, pipelines, runs, names, wide, onWide, onChange, onDelete, onSave }: Props) {
  const params = node.data.params;
  const valueOf = (f: Field) => (f.name in params ? params[f.name] : f.default);
  const visible = widget.fields.filter((f) =>
    Object.entries(f.show_if ?? {}).every(([name, allowed]) => allowed.includes(String(valueOf(widget.fields.find((x) => x.name === name)!)))),
  );
  const issues = problems.filter((p) => p.nodeId === node.id).map((p) => p.message);
  const isStale = (id: string, r: Run) => pipelines.find((p) => p.generate_id === id)?.code !== r.code;
  // widgets added after a run that didn't change the pipeline show its result too
  const covers = (id: string, r: Run) => (isStale(id, r) ? r.nodeIds : pipelines.find((p) => p.generate_id === id)!.node_ids);
  const mine = Object.entries(runs).filter(([id, r]) => covers(id, r).includes(node.id));
  const entries = mine.flatMap(([id, r]) =>
    r.result ? [{ id, name: names.get(id) ?? "Pipeline", result: r.result, seconds: r.seconds ?? 0, stale: isStale(id, r) }] : [],
  );
  const columns = [...new Set(mine.flatMap(([, r]) => columnNames(r.benchmark ? metricRows(r.benchmark) : flatten(r.result?.result ?? []))))];
  const benchmarks = mine.flatMap(([id, r]) =>
    r.benchmark?.rows.length ? [{ id, name: names.get(id) ?? "Pipeline", model: r.benchmark.summary?.model ?? "", benchmark: r.benchmark }] : [],
  );
  const ownUri = String(params.uri ?? "").trim();
  const usesSaved = node.data.type === "neo4j" && !!connection?.uri && (!ownUri || ownUri.replace(/\/+$/, "") === connection.uri.replace(/\/+$/, ""));
  const placeholders: Record<string, string> = usesSaved
    ? { uri: connection.uri, username: connection.username, password: connection.has_password ? "Saved" : "", database: connection.database }
    : {};
  const code = node.data.type === "generate" ? pipelines.find((p) => p.generate_id === node.id)?.code : null;
  const model = String(params.model ?? widget.fields[0]?.default ?? "");
  const key = node.data.type === "model" ? API_KEY_FOR.find(([prefix]) => model.startsWith(prefix))![1] : null;

  return (
    <aside className="inspector" aria-label="Selected widget">
      <header>
        <WidgetIcon type={widget.type} category={widget.category} />
        <h2>{widget.label}</h2>
        <button className="icon" onClick={() => onWide(!wide)} aria-label={wide ? "Shrink panel" : "Widen panel"} title={wide ? "Shrink panel" : "Widen panel"}>
          {wide ? <Minimize2 aria-hidden /> : <Maximize2 aria-hidden />}
        </button>
        <button className="icon" onClick={onDelete} aria-label="Delete widget" title="Delete widget"><Trash2 aria-hidden /></button>
      </header>
      <p className="note">{widget.description}</p>
      {issues.map((m) => <p className="warning" key={m}>{m}</p>)}
      {key && !catalog.api_keys[key] && <p className="warning">{key} isn't set. Set it in the terminal, then restart the app.</p>}
      {node.data.type === "local_model" && !catalog.can_run_local_models && (
        <p className="warning">Local models need more packages: pip install "text2cypher-composer[finetune]", then restart the app.</p>
      )}
      {node.data.type === "neo4j" && connection?.uri && !usesSaved && (
        <p className="note">This widget has its own address, so the saved connection isn't used.</p>
      )}
      {visible.map((f) => (
        <FieldInput key={f.name} field={placeholders[f.name] ? { ...f, placeholder: placeholders[f.name] } : f} value={valueOf(f)} columns={columns} models={models} params={params} onChange={(v) => onChange({ ...params, [f.name]: v })} />
      ))}
      {code && <div className="toolbar"><CopyButton text={code} label="Copy as Python" /></div>}
      {widget.category === "Save" && (mine.length ? mine.map(([id, r]) => <SaveButton key={id} save={() => onSave(r, id)} />) : <p className="note">Run the pipeline, then save its result here.</p>)}
      {node.data.type === "compare" && mine.filter(([, r]) => r.error).map(([id, r]) => <p className="error" key={id}>{names.get(id)}: {r.error}</p>)}
      {node.data.type === "compare" ? <Compare entries={entries} benchmarks={benchmarks} /> : mine.map(([id, r]) => (
        <Results key={id} type={node.data.type} params={params} run={r} title={mine.length > 1 ? names.get(id) ?? "Result" : null}
          stale={isStale(id, r)} />
      ))}
    </aside>
  );
}
