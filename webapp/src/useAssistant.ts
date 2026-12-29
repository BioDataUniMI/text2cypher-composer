import { useEffect, useMemo, useRef, useState } from "react";
import { askAssistant, type Graph } from "./api";
import { chatModels, decide, restoreChoice, storeChoice, type ChatModel, type Choice } from "./assistantModel";
import { metrics } from "./metrics";
import type { Catalog, Change, ChatMessage, LastResult, Params, Run, Training, TuningForm, WidgetNodeType } from "./types";

export const TUNING = "finetuning"; // what proposals for the Fine-tuning page have in place of a widget's id
const SETTLE_MS = 1500; // a model's name being typed isn't a new model at every letter

/** The facts about the last runs that help giving advice: never the rows. */
function describeRuns(runs: Record<string, Run>, names: Map<string, string>, isStale: (id: string, r: Run) => boolean): LastResult[] {
  return Object.entries(runs).filter(([, r]) => r.result || r.error || r.benchmark?.rows.length).map(([id, r]) => ({
    name: names.get(id) ?? "Pipeline",
    cypher: r.result?.cypher ?? null,
    error: r.error ?? r.benchmark?.error ?? r.result?.execution_error ?? null,
    rows: r.result && r.result.executed ? r.result.row_count : null,
    prompt_tokens: r.result?.prompt_tokens ?? null,
    metrics: r.benchmark?.rows.length ? { questions: r.benchmark.rows.length, ...Object.fromEntries(metrics(r.benchmark.rows, r.benchmark.summary?.k ?? 1)) } : {},
    stale: isStale(id, r),
  }));
}

interface Options {
  catalog: Catalog;
  nodes: WidgetNodeType[];
  graph: Graph;
  runs: Record<string, Run>;
  names: Map<string, string>;
  isStale: (id: string, r: Run) => boolean;
  tuning: TuningForm | null; // when the Fine-tuning page is open
  trainings: Training[];
  onChange: (changes: { node_id: string; field: string; value: unknown }[]) => void;
}

export function useAssistant({ catalog, nodes, graph, runs, names, isStale, tuning, trainings, onChange }: Options) {
  const defaults = useMemo(
    () => Object.fromEntries(catalog.widgets.map((w) => [w.type, Object.fromEntries(w.fields.map((f) => [f.name, f.default])) as Params])),
    [catalog],
  );
  const live = chatModels(nodes, defaults, catalog.api_keys, catalog.can_run_local_models);
  const signature = live.map((m) => m.key).join("\n");
  const [settled, setSettled] = useState(signature);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(signature), SETTLE_MS);
    return () => clearTimeout(timer);
  }, [signature]);

  const [open, setOpen] = useState(false);
  const [choice, setChoice] = useState<Choice | null>(restoreChoice);
  const [choosing, setChoosing] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [waiting, setWaiting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const conversation = useRef(0);
  const current = useRef<ChatModel | null>(null);
  useEffect(() => storeChoice(choice), [choice]);

  const steady = settled === signature;
  const decision = decide(live, choice, current.current);
  // while a name is being typed, the model in use stays and nothing is asked
  const model = steady ? decision.model : live.find((m) => m.key === current.current?.key) ?? current.current;
  useEffect(() => {
    if (steady && model) current.current = model;
  });
  const question = choosing && live.length ? { kind: "choose" as const, options: live } : steady ? decision.question : null;

  const results = describeRuns(runs, names, isStale);
  const troubled = results.find((r) => !r.stale && (r.error || r.rows === 0));
  /** Make the proposed changes, or put back what was there before. */
  const apply = (index: number, undo: boolean) => {
    const changes = messages[index].changes!;
    onChange(changes.map((c: Change) => ({ node_id: c.node_id, field: c.field, value: undo ? c.before : c.value })));
    setMessages(messages.map((m, i) => (i === index ? { ...m, applied: !undo } : m)));
  };
  const pipelineHint = !troubled ? null : `Why did the last query${results.length > 1 ? ` of the pipeline "${troubled.name}"` : ""} ${troubled.error ? "fail, and how can I fix it" : "return nothing, and what can I try"}?`;
  const tuningHint = trainings[0]?.status === "failed" ? `Why did the training "${trainings[0].name}" fail, and how can I fix it?` : null;
  const canApply = (changes: Change[]) => changes.every((c) => c.node_id === TUNING || nodes.some((n) => n.id === c.node_id));

  const settle = (key: string | null) => {
    setChoice({ key, seen: [...new Set([...live.map((m) => m.key), ...(key ? [key] : [])])] });
    setChoosing(false);
  };
  const ask = async (content: string) => {
    if (!model) return;
    const id = conversation.current;
    // a question that got no answer is replaced: turns must alternate
    const history = messages.at(-1)?.role === "user" ? messages.slice(0, -1) : messages;
    const next: ChatMessage[] = [...history, { role: "user", content }];
    setMessages(next);
    setWaiting(true);
    setError(null);
    try {
      const { answer, changes } = await askAssistant(model, next, graph, results, tuning);
      if (conversation.current === id) setMessages([...next, { role: "assistant", content: answer, changes }]);
    } catch (e) {
      if (conversation.current === id) setError(e instanceof Error ? e.message : String(e));
    }
    if (conversation.current === id) setWaiting(false);
  };

  return {
    open, setOpen, question,
    panel: {
      model, models: live, messages, waiting, error, onAsk: ask, onApply: apply, canApply,
      tuning: !!tuning, hint: tuning ? tuningHint : pipelineHint,
      onClear: () => {
        conversation.current++;
        setMessages([]);
        setError(null);
        setWaiting(false);
      },
      onChoose: () => setChoosing(true),
    },
    answers: {
      onUse: (m: ChatModel) => {
        current.current = m;
        settle(m.key);
        setOpen(true);
      },
      onKeep: () => settle(current.current?.key ?? null),
      onOff: () => {
        current.current = null;
        settle(null);
      },
      isOn: !!model,
    },
  };
}
