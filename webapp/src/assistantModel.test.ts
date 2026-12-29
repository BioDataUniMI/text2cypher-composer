import { expect, test } from "vitest";
import { chatModels, decide, type ChatModel } from "./assistantModel";
import { makeNode } from "./canvas";

const at = { x: 0, y: 0 };
const keys = { OPENAI_API_KEY: true, ANTHROPIC_API_KEY: false };
const list = (...nodes: [string, object][]) =>
  chatModels(nodes.map(([type, params]) => makeNode(type, at, params as never)), { model: { model: "gpt" } }, keys, true).map((m) => m.key);
const m = (key: string): ChatModel => ({ key, label: key, type: "model", params: {} });
const [a, b, c] = ["a", "b", "c"].map(m);

test("only models ready to chat are offered, once each", () => {
  expect(list(["model", {}], ["model", { model: "gpt" }], ["model", { model: "claude-x" }], ["question", {}])).toEqual(["gpt"]);
  expect(list(["endpoint", { model: "", base_url: "http://h/v1" }], ["endpoint", { model: "l", base_url: "http://h/v1", api_key: "s3cret" }])).toEqual(["l @ http://h/v1"]);
  expect(list(["local_model", { model_id: "q" }], ["local_model", { model_id: "q2", adapter_path: "/a" }])).toEqual(["local q"]);
});

test("the assistant is never turned on without asking", () => {
  expect(decide([], null, null)).toEqual({ model: null, question: null });
  expect(decide([a], null, null)).toEqual({ model: null, question: { kind: "choose", options: [a] } });
  expect(decide([a, b], null, null)).toEqual({ model: null, question: { kind: "choose", options: [a, b] } });
  expect(decide([a, b], { key: "b", seen: ["a", "b"] }, null)).toEqual({ model: b, question: null });
});

test("a new model is proposed, and the old one stays until the user agrees", () => {
  expect(decide([a, b, c], { key: "b", seen: ["a", "b"] }, b)).toEqual({ model: b, question: { kind: "switch", from: "b", to: c } });
  expect(decide([b], { key: "a", seen: ["a"] }, a)).toEqual({ model: a, question: { kind: "switch", from: "a", to: b } });
  expect(decide([b], { key: "a", seen: ["a", "b"] }, a)).toEqual({ model: a, question: null }); // they chose to keep it
});

test("a refusal is respected, also when models are added", () => {
  expect(decide([a, b, c], { key: null, seen: ["a"] }, null)).toEqual({ model: null, question: null });
});

test("a saved choice that is no longer on the canvas is asked again", () => {
  expect(decide([b], { key: "a", seen: ["a"] }, null)).toEqual({ model: null, question: { kind: "choose", options: [b] } });
});
