export interface Box { x: number; y: number; width: number; height: number }
type Size = Pick<Box, "width" | "height">;
export type Side = "below" | "right" | "left" | "inside";

export interface Step {
  title: string;
  text: string[];
  target: string; // CSS selector
  side: Side;
}

export const STEPS: Step[] = [
  {
    title: "Build a pipeline by connecting widgets",
    text: [
      "Each circle is a widget. Read from left to right: a question, a model and a database go into Generate Cypher, and its result goes to the widgets that show it.",
      "You can use the app while you follow these steps.",
    ],
    target: ".canvas", side: "inside",
  },
  {
    title: "Connect your database",
    text: ["Enter your Neo4j address, user and password here. You only need to do it once: every pipeline will use them."],
    target: ".connection", side: "below",
  },
  {
    title: "Start from an example",
    text: ["This list holds ready-made pipelines and the files you open. Choose one and change it, or save your own with Save."],
    target: '.topbar select[aria-label="Pipeline"]', side: "below",
  },
  {
    title: "Add widgets",
    text: [
      "Click a widget or drag it to the canvas. To connect two, drag from the grey tab on the right of one to the left of the other.",
      "The connections decide the technique. For example, adding Schema shows the model the graph's structure.",
    ],
    target: ".toolbox", side: "right",
  },
  {
    title: "Ask your question",
    text: ["Click the Question widget and write your question in this panel. Every widget has its settings here: in Model, for example, you choose which LLM to use.", "If something is missing or can't be combined, a message under the canvas says what to fix."],
    target: ".inspector", side: "left",
  },
  {
    title: "Run it",
    text: ["Run generates the query and executes it. Then click Cypher, Table or Chart to see the result."],
    target: ".topbar > button.primary", side: "below",
  },
  {
    title: "Go further",
    text: [
      "Connect two pipelines to Compare to see them side by side. Replace Question with Benchmark to measure a pipeline on many questions.",
      "The Fine-tuning page trains a model on your own examples. Once a model is set, you can turn on the Assistant for explanations and advice. You can reopen this tutorial from the top bar.",
    ],
    target: ".pages", side: "below",
  },
];

const GAP = 12;

/** Where the card goes: next to its target, and always inside the window. */
export function place(target: Box | null, card: Size, view: Size, side: Side): { x: number; y: number } {
  const t = target ?? { x: 0, y: 0, ...view };
  const x = side === "right" ? t.x + t.width + GAP : side === "left" ? t.x - card.width - GAP : t.x + t.width / 2 - card.width / 2;
  const y = !target || side === "inside" ? t.y + t.height - card.height - 2 * GAP : side === "below" ? t.y + t.height + GAP : t.y + 5 * GAP;
  const clamp = (v: number, room: number) => Math.max(GAP, Math.min(v, room - GAP));
  return { x: clamp(x, view.width - card.width), y: clamp(y, view.height - card.height) };
}
