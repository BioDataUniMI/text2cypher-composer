import type { Params, WidgetNodeType } from "./types";

/** A model on the canvas the assistant could use. */
export interface ChatModel {
  key: string; // tells models apart, without secrets
  label: string;
  type: string;
  params: Params;
}

const API_KEY_FOR: [prefix: string, key: string][] = [
  ["claude", "ANTHROPIC_API_KEY"], ["gemini", "GOOGLE_API_KEY"], ["deepseek", "DEEPSEEK_API_KEY"], ["", "OPENAI_API_KEY"],
];
export const apiKeyFor = (model: string) => API_KEY_FOR.find(([prefix]) => model.startsWith(prefix))![1];

const host = (url: string) => {
  try {
    return new URL(url).host;
  } catch {
    return "";
  }
};

/** The different models on the canvas that are ready to chat. `defaults` are the catalog's values, by widget type. */
export function chatModels(nodes: WidgetNodeType[], defaults: Record<string, Params>, apiKeys: Record<string, boolean>, canRunLocal: boolean): ChatModel[] {
  const found = new Map<string, ChatModel>();
  for (const { data } of nodes) {
    const params = { ...defaults[data.type], ...data.params };
    const text = (name: string) => String(params[name] ?? "").trim();
    let model: ChatModel | null = null;
    if (data.type === "model" && text("model") && apiKeys[apiKeyFor(text("model"))]) {
      model = { key: text("model"), label: text("model"), type: data.type, params };
    } else if (data.type === "endpoint" && text("model") && host(text("base_url"))) {
      model = { key: `${text("model")} @ ${text("base_url")}`, label: `${text("model")} (${host(text("base_url"))})`, type: data.type, params };
    } else if (data.type === "local_model" && canRunLocal && text("model_id") && !text("adapter_path")) {
      // models with an adapter were trained to write queries, not to chat
      model = { key: `local ${text("model_id")}`, label: `${text("model_id")} (local)`, type: data.type, params };
    }
    if (model) found.set(model.key, model);
  }
  return [...found.values()];
}

/** What the user decided, or null while there's only been one model to use. */
export interface Choice {
  key: string | null; // null: they don't want the assistant
  seen: string[]; // the models they decided among: only a new one is worth asking again
}

export type Question = { kind: "choose"; options: ChatModel[] } | { kind: "switch"; from: string; to: ChatModel };

/**
 * Which model answers, and whether to ask the user about it.
 * `current` is the model in use until now: it stays in use until the user agrees to change it.
 */
export function decide(models: ChatModel[], choice: Choice | null, current: ChatModel | null, talking: boolean): { model: ChatModel | null; question: Question | null } {
  if (!models.length) return { model: null, question: null };
  if (choice && choice.key === null) {
    const isNew = models.some((m) => !choice.seen.includes(m.key));
    return { model: null, question: isNew && models.length > 1 ? { kind: "choose", options: models } : null };
  }
  const usedKey = choice?.key ?? (talking ? current?.key : undefined);
  if (usedKey === undefined) {
    return models.length === 1 ? { model: models[0], question: null } : { model: null, question: { kind: "choose", options: models } };
  }
  const onCanvas = models.find((m) => m.key === usedKey);
  const used = onCanvas ?? (current?.key === usedKey ? current : null);
  const seen = choice?.seen ?? [usedKey];
  const added = models.filter((m) => m.key !== usedKey && !seen.includes(m.key));
  if (!used) return models.length === 1 ? { model: models[0], question: null } : { model: null, question: { kind: "choose", options: models } };
  if (!added.length) return { model: used, question: null };
  return { model: used, question: added.length === 1 ? { kind: "switch", from: used.label, to: added[0] } : { kind: "choose", options: onCanvas ? models : [used, ...models] } };
}

const STORAGE_KEY = "composer-assistant";
export function restoreChoice(): Choice | null {
  try {
    const c = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null");
    return c && Array.isArray(c.seen) && (c.key === null || typeof c.key === "string") ? c : null;
  } catch {
    return null;
  }
}
export const storeChoice = (choice: Choice | null) => localStorage.setItem(STORAGE_KEY, JSON.stringify(choice));
