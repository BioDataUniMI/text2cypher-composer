import { Send, X } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import type { ChatModel, Question } from "./assistantModel";
import { Markdown } from "./markdown";
import type { ChatMessage } from "./types";

const STARTERS = ["What does this pipeline do?", "Is anything missing before I can run it?", "How can I improve the results?"];

interface Props {
  model: ChatModel | null;
  models: ChatModel[];
  messages: ChatMessage[];
  waiting: boolean;
  error: string | null;
  onAsk: (text: string) => void;
  onClear: () => void;
  onChoose: () => void;
  onClose: () => void;
}

export function Assistant({ model, models, messages, waiting, error, onAsk, onClear, onChoose, onClose }: Props) {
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
        <p className="note">Answers with {model.label}{models.length > 1 && <> <button className="link" onClick={onChoose}>Change</button></>}</p>
      ) : models.length ? (
        <p className="note">The assistant is off. <button className="link" onClick={onChoose}>Choose a model</button></p>
      ) : (
        <p className="warning">Set a model first: the assistant uses the one that writes your queries. Add a Model or Model endpoint widget and choose a model. Its API key must be set too, if it needs one.</p>
      )}
      <div className="chat" ref={list} aria-live="polite">
        {model && !messages.length && (
          <>
            <p>Ask me how the app works, or about the pipeline on your canvas.</p>
            <ul className="starters">{STARTERS.map((s) => <li key={s}><button onClick={() => onAsk(s)}>{s}</button></li>)}</ul>
            <p className="note">Your messages, the canvas, and the last queries and errors are sent to the model, and may cost money like any other request. Passwords, keys, addresses and database rows aren't.</p>
            {model.label.startsWith("ft:") && <p className="note">This model was fine-tuned, so it may answer with a query. If it does, choose another one.</p>}
          </>
        )}
        {messages.map((m, i) => <div key={i} className={`message ${m.role}`}>{m.role === "user" ? m.content : <Markdown text={m.content} />}</div>)}
        {waiting && <p className="note">Thinking…</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </div>
      <form onSubmit={submit}>
        <textarea aria-label="Your message" rows={2} maxLength={4000} value={text} disabled={!model} placeholder={model ? "Write a question" : ""} onChange={(e) => setText(e.target.value)} onKeyDown={enter} />
        <button className="primary" disabled={!model || waiting || !text.trim()} aria-label="Send" title="Send"><Send aria-hidden /></button>
      </form>
    </section>
  );
}

/** Asks which model the assistant should use. It doesn't block the page: the user may still be editing. */
export function AssistantQuestion({ question, onUse, onKeep, onOff }: { question: Question; onUse: (m: ChatModel) => void; onKeep: () => void; onOff: () => void }) {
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
          <h2>Enable the assistant?</h2>
          <p>It explains the app and helps with your pipeline. Choose which of your models should answer.</p>
          <ul>{question.options.map((m) => <li key={m.key}><button onClick={() => onUse(m)}>{m.label}</button></li>)}</ul>
          <div className="actions"><button onClick={onOff}>Not now</button></div>
        </>
      )}
    </section>
  );
}
