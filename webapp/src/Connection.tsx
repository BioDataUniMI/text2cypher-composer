import { Database } from "lucide-react";
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { forgetConnection, saveConnection, testConnection } from "./api";
import type { SavedConnection } from "./types";

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** The button in the top bar, and the panel with the connection every Neo4j widget uses by default. */
export function Connection({ saved, onChange }: { saved: SavedConnection | null; onChange: (c: SavedConnection) => void }) {
  const id = useId();
  const dialog = useRef<HTMLDialogElement>(null);
  const [values, setValues] = useState({ uri: "", username: "", password: "", database: "" });
  const [remember, setRemember] = useState(true);
  const [state, setState] = useState<{ busy?: string; ok?: string; error?: string }>({});
  useEffect(() => {
    if (!saved) return;
    setValues({ uri: saved.uri, username: saved.username, password: "", database: saved.database });
    setRemember(saved.remember);
  }, [saved]);

  // the saved password only goes with the server and user it was saved for
  const keeps = !!saved?.has_password && values.uri.trim() === saved.uri && values.username.trim() === saved.username;
  const open = () => {
    setState({});
    dialog.current!.showModal();
  };
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setState({ busy: "Saving…" });
    try {
      onChange(await saveConnection({ ...values, password: values.password || (keeps ? null : ""), remember }));
      setState({ busy: "Saved. Connecting…" });
      const { error } = await testConnection();
      setState(error ? { error: `Saved, but the connection failed: ${error}` } : { ok: "Saved. The connection works." });
    } catch (err) {
      setState({ error: message(err) });
    }
  };
  const forget = async () => {
    try {
      onChange(await forgetConnection());
      setState({ ok: "Removed from this computer." });
    } catch (err) {
      setState({ error: message(err) });
    }
  };
  const field = (name: keyof typeof values, label: string, placeholder = "") => (
    <div className="field">
      <label htmlFor={`${id}-${name}`}>{label}</label>
      <input id={`${id}-${name}`} type={name === "password" ? "password" : "text"} value={values[name]} placeholder={placeholder}
        required={name === "uri"} autoComplete={name === "password" ? "new-password" : "off"} spellCheck={false}
        onChange={(e) => setValues({ ...values, [name]: e.target.value })} />
    </div>
  );

  return (
    <>
      <button className="connection" onClick={open} title={saved?.uri ? `Neo4j connection: ${saved.uri}` : "Set the Neo4j connection"}>
        <Database aria-hidden /><span>{saved?.uri ? saved.database || "Neo4j" : "Neo4j endpoint"}</span>
      </button>
      <dialog ref={dialog} className="connection-panel" aria-labelledby={`${id}-title`} onClick={(e) => e.target === dialog.current && dialog.current!.close()}>
        <form onSubmit={submit}>
          <h2 id={`${id}-title`}>Neo4j connection</h2>
          <p className="note">Used by every pipeline. To use another database in one of them, fill in the fields of its Neo4j widget.</p>
          {field("uri", "URI", "neo4j+s://host:7687")}
          {field("username", "Username")}
          {field("password", "Password", keeps ? "Saved: leave empty to keep it" : "")}
          {field("database", "Database", "The server's default")}
          <label className="check"><input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />Remember the password on this computer</label>
          <p className="note">{remember ? "It's stored unencrypted, in a file only your user account can read." : "You'll enter it again when the app is restarted."}</p>
          {state.busy && <p className="note" role="status">{state.busy}</p>}
          {state.ok && <p className="success" role="status">{state.ok}</p>}
          {state.error && <p className="error" role="alert">{state.error}</p>}
          <div className="actions">
            <button type="submit" className="primary" disabled={!!state.busy}>Save and test</button>
            {saved?.uri && <button type="button" disabled={!!state.busy} onClick={forget}>Forget</button>}
            <span className="spacer" />
            <button type="button" onClick={() => dialog.current!.close()}>Close</button>
          </div>
        </form>
      </dialog>
    </>
  );
}
