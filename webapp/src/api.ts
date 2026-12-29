import type { Canvas, Catalog, Comparison, Models, Pipeline, Result, Row } from "./types";

async function request<T>(path: string, body?: unknown): Promise<T> {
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
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === "string" ? detail : `The server answered with error ${response.status}.`);
  }
  return data as T;
}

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
