import type { BenchmarkInfo, BenchmarkRun, Canvas, Catalog, Change, ChatMessage, Comparison, FineTuningInfo, LastResult, LoRA, Models, Params, Pipeline, Result, Row, SavedConnection, Split, Training, TuningForm } from "./types";

async function send(path: string, body?: unknown): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, body === undefined ? undefined : {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the app's server. Is text2cypher-composer-app still running?");
  }
  if (!response.ok) {
    const detail = (await response.json().catch(() => null))?.detail;
    // a list describes the values that were refused
    if (Array.isArray(detail)) throw new Error(detail.map((d) => `${d.loc?.at(-1)}: ${d.msg}`).join("\n"));
    throw new Error(typeof detail === "string" ? detail : `The server answered with error ${response.status}.`);
  }
  return response;
}

const request = async <T,>(path: string, body?: unknown): Promise<T> => (await send(path, body)).json();

export const toGraph = ({ nodes, edges }: Canvas) => ({
  nodes: nodes.map((n) => ({ id: n.id, type: n.data.type, params: n.data.params })),
  edges: edges.map((e) => ({ source: e.source, target: e.target })),
});

export type Graph = ReturnType<typeof toGraph>;

export const getCatalog = () => request<Catalog>("/api/catalog");

export const getModels = () => request<Models>("/api/models");

interface QueryResult { cypher: string; rows: Row[] }
export const compare = (a: QueryResult, b: QueryResult) => request<Comparison>("/api/compare", { a, b });

export const getEndpointModels = (baseUrl: string, apiKey: string) =>
  request<{ models: string[]; error: string | null }>("/api/endpoint-models", { base_url: baseUrl, api_key: apiKey });

export const compile = (graph: Graph) => request<{ pipelines: Pipeline[] }>("/api/compile", graph);

export const run = (graph: Graph, generateId: string) =>
  request<{ result: Result; seconds: number }>("/api/run", { graph, generate_id: generateId });

export const getBenchmarks = () => request<BenchmarkInfo[]>("/api/benchmarks");
export const uploadBenchmark = (files: Record<string, string>) => request<BenchmarkInfo>("/api/benchmarks", { files });
export const startBenchmark = (graph: Graph, generateId: string) =>
  request<BenchmarkRun>("/api/benchmark-runs", { graph, generate_id: generateId });
export const benchmarkProgress = (id: string, after: number) => request<BenchmarkRun>(`/api/benchmark-runs/${id}?after=${after}`);
export const stopBenchmark = (id: string) => request<object>(`/api/benchmark-runs/${id}/stop`, {});
export const benchmarkReport = (id: string) => request<Row[]>(`/api/benchmark-runs/${id}/report`);
export const benchmarkExcel = async (id: string) => (await send(`/api/benchmark-runs/${id}/report?format=xlsx`)).blob();
export const excel = async (rows: Row[]) => (await send("/api/excel", { rows })).blob();

export const getFineTuning = () => request<FineTuningInfo>("/api/finetune");
export const splitDataset = (dataset: string, testPercent: number) => request<Split>("/api/finetune/split", { dataset, test_percent: testPercent });
export const exportChat = async (dataset: string, testPercent: number) =>
  (await send("/api/finetune/jsonl", { dataset, test_percent: testPercent })).blob();
export const getTrainings = () => request<Training[]>("/api/finetune/runs");
export const startTraining = (settings: { name: string; dataset: string; test_percent: number; training: LoRA }) =>
  request<Training>("/api/finetune/runs", settings);
export const stopTraining = (name: string) => request<object>(`/api/finetune/runs/${encodeURIComponent(name)}/stop`, {});

export const getConnection = () => request<SavedConnection>("/api/connection");
export const saveConnection = (c: { uri: string; username: string; password: string | null; database: string; remember: boolean }) =>
  request<SavedConnection>("/api/connection", c);
export const testConnection = () => request<{ error: string | null }>("/api/connection/test", {});
export const forgetConnection = () => request<SavedConnection>("/api/connection/forget", {});

const TEXT_SETTINGS = ["base_model", "load_in_4bit"];
const toNumber = (v: string) => (v.trim() === "" ? null : Number(v));
/** The form as the server wants it, with null for what is empty. */
export const describeForm = (f: TuningForm) => ({
  dataset: f.dataset, name: f.name, test_percent: toNumber(f.testPercent),
  training: Object.fromEntries(Object.entries(f.lora).map(([k, v]) => [k, typeof v === "string" && !TEXT_SETTINGS.includes(k) ? toNumber(v) : v])),
});

export const askAssistant = (
  model: { type: string; params: Params }, messages: ChatMessage[], graph: Graph, results: LastResult[], tuning: TuningForm | null,
) => request<{ answer: string; changes: Change[] }>("/api/assistant", { model: { id: "assistant", type: model.type, params: model.params }, messages: messages.map(({ role, content }) => ({ role, content })), graph, results, tuning: tuning && describeForm(tuning) });
