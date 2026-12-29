import type { TuningForm } from "./types";

/** The form after the assistant's changes: numbers become text again, as in the inputs. */
export function applyToForm(form: TuningForm, changes: { field: string; value: unknown }[]): TuningForm {
  const next = { ...form, lora: { ...form.lora } };
  for (const { field, value } of changes) {
    const typed = typeof value === "boolean" ? value : String(value ?? "");
    if (field === "test_percent") next.testPercent = String(typed);
    else next.lora[field] = typed;
  }
  return next;
}
