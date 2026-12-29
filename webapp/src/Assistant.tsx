import { Check, Send, Undo2, X } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import type { ChatModel, Question } from "./assistantModel";
import { Markdown } from "./markdown";
import type { Change, ChatMessage } from "./types";

const STARTERS = ["What does this pipeline do?", "Is anything missing before I can run it?", "How can I improve this pipeline?"];
const TUNING_STARTERS = ["Is fine-tuning worth it for me?", "Are these settings right for my examples?", "How do I know if the trained model is better?"];

const show = (v: unknown) => (Array.isArray(v) ? v.join(", ") : v === null || v === undefined || v === "" ? "empty" : v === true ? "on" : v === false ? "off" : String(v));

function Proposal({ changes, applied, possible, onApply }: { changes: Change[]; applied: boolean; possible: boolean; onApply: (undo: boolean) => void }) {
  return (
    <div className="proposal">
      <h3>Proposed change</h3>
      <dl>
        {changes.map((c) => (
          <div key={c.node_id + c.field}><dt>{c.widget}, {c.setting}</dt><dd><del>{show(c.before)}</del> <ins>{show(c.value)}</ins></dd></div>
        ))}
      </dl>
      {!possible ? <p className="note">These widgets are no longer on the canvas.</p>
        : applied ? <p className="applied"><Check aria-hidden />Applied <button className="small" onClick={() => onApply(true)}><Undo2 aria-hidden />Undo</button></p>
          : <div><button className="small primary" onClick={() => onApply(false)}>Apply</button></div>}
    </div>
  );
}

interface Props {
  model: ChatModel | null;
  models: ChatModel[];
  messages: ChatMessage[];
  waiting: boolean;
  error: string | null;
  hint: string | null;
  tuning: boolean; // whether the Fine-tuning page is open
  canApply: (changes: Change[]) => boolean;
  onApply: (index: number, undo: boolean) => void;
  onAsk: (text: string) => void;
  onClear: () => void;
  onChoose: () => void;
  onClose: () => void;
}

export function Assistant({ model, models, messages, waiting, error, hint, tuning, canApply, onApply, onAsk, onClear, onChoose, onClose }: Props) {
  const [text, setText] = useState("");
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    list.current?.scrollTo({ top: list.current.scrollHeight });
  }, [messages, waiting, error]);
  const send = () => {
    if (!text.trim() || waiting) return;
    onAsk(text.trim());
    setText("");
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    send();
  };
  const enter = (e: KeyboardEvent) => {
    if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return;
    e.preventDefault();
    send();
  };
  return (
    <section className="assistant-panel" role="region" aria-label="Assistant">
      <header>
        <h2>Assistant</h2>
        {messages.length > 0 && <button className="small" disabled={waiting} onClick={onClear}>New chat</button>}
        <button className="icon" onClick={onClose} aria-label="Close assistant" title="Close assistant"><X aria-hidden /></button>
      </header>
      {model ? (
        <p className="note">Answers with {model.label} <button className="link" onClick={onChoose}>{models.length > 1 ? "Change" : "Turn off"}</button></p>
      ) : models.length ? (
        <p className="note">The assistant is off. <button className="link" onClick={onChoose}>Turn it on</button></p>
      ) : (
        <p className="warning">Set a model first: the assistant uses the one that writes your queries. {tuning ? "On the Pipelines page, add" : "Add"} a Model or Model endpoint widget and choose a model. Its API key must be set too, if it needs one.</p>
      )}
      <div className="chat" ref={list} aria-live="polite">
        {model && !messages.length && (
          <>
            <p>{tuning ? "I can explain fine-tuning, help you choose the settings and read how a training went." : "I can explain the app, find what's wrong with your pipeline and suggest how to improve it."} You decide whether to apply what I propose.</p>
            <ul className="starters">{(tuning ? TUNING_STARTERS : STARTERS).map((s) => <li key={s}><button onClick={() => onAsk(s)}>{s}</button></li>)}</ul>
            <p className="note">Your messages, the canvas, {tuning ? "this page's settings, and the progress and logs of your trainings" : "and the last queries, errors and metrics"} are sent to the model, and may cost money like any other request. Passwords, keys, addresses{tuning ? ", training examples" : ""} and database rows aren't.</p>
            {model.label.startsWith("ft:") && <p className="note">This model was fine-tuned, so it may answer with a query. If it does, choose another one.</p>}
          </>
        )}
        {messages.map((m, i) => <div key={i} className={`message ${m.role}`}>{m.role === "user" ? m.content : <Markdown text={m.content} />}{!!m.changes?.length && (
          <Proposal changes={m.changes} applied={!!m.applied} possible={canApply(m.changes)} onApply={(undo) => onApply(i, undo)} />
        )}</div>)}
        {waiting && <p className="note">Thinking…</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </div>
      {model && hint && !waiting && messages.at(-2)?.content !== hint && <button className="hint" onClick={() => onAsk(hint)}>{hint}</button>}
      <form onSubmit={submit}>
        <textarea aria-label="Your message" rows={2} maxLength={4000} value={text} disabled={!model} placeholder={model ? "Write a question" : ""} onChange={(e) => setText(e.target.value)} onKeyDown={enter} />
        <button className="primary" disabled={!model || waiting || !text.trim()} aria-label="Send" title="Send"><Send aria-hidden /></button>
      </form>
    </section>
  );
}

/** Asks which model the assistant should use. It doesn't block the page: the user may still be editing. */
export function AssistantQuestion({ question, isOn, onUse, onKeep, onOff }: { question: Question; isOn: boolean; onUse: (m: ChatModel) => void; onKeep: () => void; onOff: () => void }) {
  return (
    <section className="assistant-question" role="dialog" aria-label="Assistant's model">
      {question.kind === "switch" ? (
        <>
          <h2>Change the assistant's model?</h2>
          <p>You added {question.to.label}. The assistant uses {question.from}.</p>
          <div className="actions">
            <button className="primary" onClick={() => onUse(question.to)}>Use {question.to.label}</button>
            <button onClick={onKeep}>Keep {question.from}</button>
          </div>
        </>
      ) : (
        <>
          <h2>{isOn ? "Assistant's model" : "Turn on the assistant?"}</h2>
          <p>It explains the app and gives advice on your pipelines and trainings.{" "}
            {question.options.length > 1 ? "Choose which of your models should answer." : `It would answer with ${question.options[0].label}.`} Its requests cost money like any other.</p>
          {question.options.length > 1 && <ul>{question.options.map((m) => <li key={m.key}><button onClick={() => onUse(m)}>{m.label}</button></li>)}</ul>}
          <div className="actions">
            {question.options.length === 1 && <button className="primary" onClick={() => onUse(question.options[0])}>{isOn ? "Keep it on" : "Turn on"}</button>}
            <button onClick={onOff}>{isOn ? "Turn off" : "Not now"}</button>
          </div>
        </>
      )}
    </section>
  );
}
