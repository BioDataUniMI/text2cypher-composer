import { X } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { place, STEPS, type Box } from "./tutorialSteps";

const SEEN_KEY = "composer-tutorial-seen";
export const isFirstVisit = () => !localStorage.getItem(SEEN_KEY);

/** A few steps next to the parts of the page they describe. Everything stays usable meanwhile. */
export function Tutorial({ onClose }: { onClose: () => void }) {
  const [index, setIndex] = useState(0);
  const [target, setTarget] = useState<Box | null>(null);
  const [size, setSize] = useState({ width: 320, height: 200 });
  const card = useRef<HTMLElement>(null);
  const step = STEPS[index];
  const last = index === STEPS.length - 1;

  useEffect(() => localStorage.setItem(SEEN_KEY, "yes"), []);
  useLayoutEffect(() => {
    // the page changes while the tutorial is open: follow the highlighted part
    const follow = () => {
      const r = document.querySelector(step.target)?.getBoundingClientRect();
      const box = r ? { x: r.x, y: r.y, width: r.width, height: r.height } : null;
      setTarget((old) => (JSON.stringify(old) === JSON.stringify(box) ? old : box));
      const { offsetWidth: width, offsetHeight: height } = card.current!;
      setSize((old) => (old.width === width && old.height === height ? old : { width, height }));
    };
    follow();
    const timer = setInterval(follow, 200);
    window.addEventListener("resize", follow);
    return () => {
      clearInterval(timer);
      window.removeEventListener("resize", follow);
    };
  }, [step]);
  useEffect(() => {
    const escape = (e: KeyboardEvent) => e.key === "Escape" && !document.querySelector("dialog[open]") && onClose();
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [onClose]);

  const position = place(target, size, { width: innerWidth, height: innerHeight }, step.side);
  return (
    <>
      {target && step.side !== "inside" && (
        <div className="tutorial-ring" style={{ left: target.x - 3, top: target.y - 3, width: target.width + 6, height: target.height + 6 }} />
      )}
      <section ref={card} className="tutorial" role="region" aria-label="Tutorial" style={{ left: position.x, top: position.y }}>
        <button className="icon" onClick={onClose} aria-label="Close tutorial" title="Close tutorial"><X aria-hidden /></button>
        <div aria-live="polite">
          <h2>{step.title}</h2>
          {step.text.map((t) => <p key={t}>{t}</p>)}
        </div>
        <div className="actions">
          <span className="note">{index + 1} of {STEPS.length}</span>
          <span className="spacer" />
          {!last && <button className="skip" onClick={onClose}>Skip tutorial</button>}
          {index > 0 && <button onClick={() => setIndex(index - 1)}>Back</button>}
          <button className="primary" onClick={() => (last ? onClose() : setIndex(index + 1))}>{last ? "Done" : "Next"}</button>
        </div>
      </section>
    </>
  );
}
