import { ArrowRight, Download, Play, Square } from "lucide-react";
import { useCallback, useEffect, useId, useMemo, useState } from "react";
import { exportChat, getFineTuning, getTrainings, splitDataset, startTraining, stopTraining } from "./api";
import { BenchmarkPicker } from "./Benchmark";
import { Chart } from "./Chart";
import { buildChart } from "./chartData";
import { download } from "./Results";
import { duration } from "./metrics";
import type { FineTuningInfo, LoRA, Params, Split, Training } from "./types";

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

const NUMBERS: [keyof LoRA, string, number, number | "any", string?][] = [
  ["num_train_epochs", "Epochs", 1, 1, "How many times the model sees every example."],
  ["learning_rate", "Learning rate", 0, "any"],
  ["max_length", "Longest example, tokens", 32, 1, "Question and query together: longer ones are cut."],
  ["per_device_train_batch_size", "Batch size", 1, 1, "Lower it if memory runs out."],
  ["gradient_accumulation_steps", "Batches per update", 1, 1],
  ["lora_r", "LoRA rank", 1, 1],
  ["lora_alpha", "LoRA alpha", 1, 1],
];

const STATUS: Record<Training["status"], string> = { running: "Running", done: "Done", stopped: "Stopped", failed: "Failed" };

function Item({ training: t, onStop, onUse }: { training: Training; onStop: () => void; onUse: (params: Params) => void }) {
  const chart = useMemo(() => buildChart(t.losses, "line", "step", "loss"), [t.losses]);
  const running = t.status === "running";
  return (
    <li>
      <div className="toolbar">
        <h3>{t.name}</h3>
        <span className={`state ${t.status}`}>{running ? t.phase ?? STATUS.running : STATUS[t.status]}</span>
      </div>
      <p className="note">{t.training.base_model}, {t.examples} examples from {t.dataset}, {t.training.num_train_epochs} epochs</p>
      {running && <progress max={t.steps || undefined} value={t.steps ? t.step : undefined} aria-label={`Progress of ${t.name}`} />}
      <p className="note">
        {t.steps > 0 && `Step ${t.step} of ${t.steps}. `}{t.seconds > 0 && `${duration(t.seconds)}${running ? " so far" : ""}`}
        {running && t.seconds_left ? `, about ${duration(t.seconds_left)} left` : ""}
      </p>
      {t.losses.length > 1 && <Chart chart={chart} />}
      {t.error && <p className="error">{t.error}</p>}
      {t.log && <details><summary>End of the log</summary><pre>{t.log}</pre></details>}
      {t.status === "stopped" && <p className="note">A stopped training leaves no usable model.</p>}
      {running && <div><button className="small" disabled={t.phase === "Stopping"} onClick={onStop}><Square aria-hidden />Stop</button></div>}
      {t.adapter_path && (
        <>
          <div>
            <button className="small" onClick={() => onUse({ model_id: t.training.base_model, adapter_path: t.adapter_path!, adapter_from: "finetune_lora", load_in_4bit: t.training.load_in_4bit })}>
              <ArrowRight aria-hidden />Add to the canvas
            </button>
          </div>
          {t.test_benchmark && <p className="note">To evaluate it, choose “{t.test_benchmark}” in a Benchmark widget: none of its questions were used for training.</p>}
          <p className="note path">{t.adapter_path}</p>
        </>
      )}
    </li>
  );
}

export function FineTuning({ onUse }: { onUse: (params: Params) => void }) {
  const id = useId();
  const [info, setInfo] = useState<FineTuningInfo | null>(null);
  const [trainings, setTrainings] = useState<Training[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [dataset, setDataset] = useState("");
  const [testPercent, setTestPercent] = useState("10");
  const [name, setName] = useState("");
  const [lora, setLora] = useState<Record<string, string | boolean>>({});
  const [split, setSplit] = useState<Split | null>(null);
  const [starting, setStarting] = useState(false);

  const refresh = useCallback(() => getTrainings().then(setTrainings, (e) => setError(message(e))), []);
  useEffect(() => {
    refresh();
    getFineTuning().then((i) => {
      setInfo(i);
      setLora({ ...Object.fromEntries(Object.entries(i.defaults).map(([k, v]) => [k, typeof v === "number" ? String(v) : v])), load_in_4bit: !!i.gpu });
    }, (e) => setError(message(e)));
  }, [refresh]);
  const running = trainings.some((t) => t.status === "running");
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(refresh, 2000);
    return () => clearInterval(timer);
  }, [refresh, running]);
  useEffect(() => {
    let current = true;
    setSplit(null);
    if (!dataset || testPercent === "") return;
    const timer = setTimeout(() => {
      splitDataset(dataset, Number(testPercent)).then(
        (s) => {
          if (!current) return;
          setSplit(s);
          setError(null);
        },
        (e) => current && setError(message(e)),
      );
    }, 300);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [dataset, testPercent]);

  const attempt = async (action: () => Promise<unknown>) => {
    setError(null);
    try {
      await action();
    } catch (e) {
      setError(message(e));
    }
  };
  const start = async () => {
    setStarting(true);
    await attempt(async () => {
      const values = Object.fromEntries(Object.entries(lora).map(([k, v]) => [k, NUMBERS.some(([n]) => n === k) ? Number(v) : v]));
      await startTraining({ name, dataset, test_percent: Number(testPercent), training: values as unknown as LoRA });
      setName("");
      await refresh();
    });
    setStarting(false);
  };

  if (!info) return <main className="page"><p className="note">{error ?? "Loading…"}</p></main>;
  const complete = split && split.train > 0 && name.trim() && String(lora.base_model ?? "").trim() && NUMBERS.every(([k]) => lora[k] !== "");
  return (
    <main className="page">
      <div className="column">
        <h2>Fine-tune a model</h2>
        <p className="note">Trains a LoRA adapter on your questions and queries, on the computer that runs this app. The training goes on if you close the page or the app.</p>
        {info.missing.length > 0 && <p className="warning">To train here, install the missing libraries ({info.missing.join(", ")}): <code>pip install "text2cypher-composer[finetune]"</code></p>}
        {info.gpu ? <p className="note">GPU: {info.gpu}</p> : (
          <div className="warning">
            This computer has no NVIDIA GPU, so only very small models can be trained in a reasonable time.
            <details>
              <summary>Use a server with a GPU</summary>
              <p>Install and start the app on the server with <code>text2cypher-composer-app --no-browser</code>. Close this one, then run on this computer:</p>
              <p><code>ssh -L 8321:127.0.0.1:8321 user@server</code></p>
              <p>and open http://127.0.0.1:8321.</p>
            </details>
          </div>
        )}
        <section>
          <h3>Examples</h3>
          <div className="field">
            <label htmlFor={`${id}-data`}>Questions with their queries</label>
            <BenchmarkPicker id={`${id}-data`} value={dataset} onChange={setDataset} />
          </div>
          <div className="field">
            <label htmlFor={`${id}-test`}>Kept for testing, %</label>
            <input id={`${id}-test`} type="number" min={0} max={90} value={testPercent} onChange={(e) => setTestPercent(e.target.value)} />
            <p className="note">Taken from every level, and always the same ones. They become a benchmark.</p>
          </div>
          {split && (
            <p>
              <strong>{split.train}</strong> to train, <strong>{split.test}</strong> to test
              {split.dropped > 0 && `. ${split.dropped} left out: their question or query is also in the test set`}.
            </p>
          )}
          <div>
            <button className="small" disabled={!split?.train} onClick={() => attempt(async () => download(`${dataset}-train.jsonl`, await exportChat(dataset, Number(testPercent)), "application/jsonl"))}>
              <Download aria-hidden />Training examples in chat format
            </button>
            <p className="note">A JSONL file for hosted fine-tuning services. OpenAI's own closed on 15 December 2026.</p>
          </div>
        </section>
        <section>
          <h3>Training</h3>
          <div className="field">
            <label htmlFor={`${id}-name`}>Name</label>
            <input id={`${id}-name`} type="text" value={name} autoComplete="off" onChange={(e) => setName(e.target.value)} />
          </div>
          <div className="field">
            <label htmlFor={`${id}-model`}>Starting model</label>
            <input id={`${id}-model`} type="text" list={`${id}-models`} spellCheck={false} value={String(lora.base_model ?? "")} onChange={(e) => setLora({ ...lora, base_model: e.target.value })} />
            <datalist id={`${id}-models`}>{info.models.map((m) => <option key={m} value={m} />)}</datalist>
            <p className="note">Hugging Face id or local folder. For Llama models, first accept the license on their page and run huggingface-cli login.</p>
          </div>
          <label className="check">
            <input type="checkbox" disabled={!info.gpu} checked={!!lora.load_in_4bit} onChange={(e) => setLora({ ...lora, load_in_4bit: e.target.checked })} />
            Load in 4 bits, to use less memory (NVIDIA only)
          </label>
          <details>
            <summary>More settings</summary>
            <div className="fields">
              {NUMBERS.map(([key, label, min, step, help]) => (
                <div className="field" key={key}>
                  <label htmlFor={`${id}-${key}`}>{label}</label>
                  <input id={`${id}-${key}`} type="number" min={min} step={step} value={String(lora[key] ?? "")} onChange={(e) => setLora({ ...lora, [key]: e.target.value })} />
                  {help && <p className="note">{help}</p>}
                </div>
              ))}
            </div>
          </details>
          {error && <p className="error" role="alert">{error}</p>}
          <div>
            <button className="primary" disabled={!complete || starting || running || info.missing.length > 0} onClick={start}><Play aria-hidden />{running ? "A training is running" : "Start training"}</button>
          </div>
        </section>
      </div>
      <div className="column">
        <h2>Trainings</h2>
        {trainings.length ? (
          <ul className="cards">
            {trainings.map((t) => <Item key={t.name} training={t} onUse={onUse}
              onStop={() => confirm(`Stop "${t.name}"? What it has learned so far will be lost.`) && attempt(async () => { await stopTraining(t.name); await refresh(); })} />)}
          </ul>
        ) : <p className="note">Your trainings will appear here, with their progress and the resulting models.</p>}
      </div>
    </main>
  );
}
