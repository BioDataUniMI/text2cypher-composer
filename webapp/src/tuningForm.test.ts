import { expect, test } from "vitest";
import { describeForm } from "./api";
import { applyToForm } from "./tuningForm";

const form = { dataset: "d", testPercent: "10", name: "", lora: { base_model: "m", load_in_4bit: true, lora_r: "16", learning_rate: "" } };

test("the assistant's changes reach the form, and can be undone", () => {
  const changed = applyToForm(form, [{ field: "test_percent", value: 20 }, { field: "lora_r", value: 8 }, { field: "learning_rate", value: 0.0001 }, { field: "load_in_4bit", value: false }]);
  expect(changed).toEqual({ ...form, testPercent: "20", lora: { base_model: "m", load_in_4bit: false, lora_r: "8", learning_rate: "0.0001" } });
  expect(applyToForm(changed, [{ field: "test_percent", value: 10 }, { field: "lora_r", value: 16 }, { field: "learning_rate", value: null }, { field: "load_in_4bit", value: true }])).toEqual(form);
});

test("what is empty is sent as missing, not as zero", () => {
  expect(describeForm(form)).toEqual({ dataset: "d", name: "", test_percent: 10, training: { base_model: "m", load_in_4bit: true, lora_r: 16, learning_rate: null } });
  expect(describeForm({ ...form, testPercent: "" }).test_percent).toBeNull();
});
