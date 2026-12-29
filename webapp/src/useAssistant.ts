import { useEffect, useMemo, useRef, useState } from "react";
import { askAssistant, type Graph } from "./api";
import { chatModels, decide, restoreChoice, storeChoice, type ChatModel, type Choice } from "./assistantModel";
import type { Catalog, ChatMessage, Params, Run, WidgetNodeType } from "./types";

const SETTLE_MS = 1500; // a model's name being typed isn't a new model at every letter

export function useAssistant(catalog: Catalog, nodes: WidgetNodeType[], graph: Graph, runs: Record<string, Run>, names: Map<string, string>) {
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
  const decision = decide(live, choice, current.current, messages.length > 0);
  // while a name is being typed, the model in use stays and nothing is asked
  const model = steady ? decision.model : live.find((m) => m.key === current.current?.key) ?? current.current;
  useEffect(() => {
    if (steady) current.current = model;
  });
  const question = choosing && live.length ? { kind: "choose" as const, options: live } : steady ? decision.question : null;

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
    const results = Object.entries(runs).filter(([, r]) => r.result || r.error).map(([key, r]) => ({
      name: names.get(key) ?? "Pipeline", cypher: r.result?.cypher ?? null, error: r.error ?? r.result?.execution_error ?? null,
    }));
    try {
      const { answer } = await askAssistant(model, next, graph, results);
      if (conversation.current === id) setMessages([...next, { role: "assistant", content: answer }]);
    } catch (e) {
      if (conversation.current === id) setError(e instanceof Error ? e.message : String(e));
    }
    if (conversation.current === id) setWaiting(false);
  };

  return {
    open, setOpen, question,
    panel: {
      model, models: live, messages, waiting, error, onAsk: ask,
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
      onOff: () => settle(null),
    },
  };
}
