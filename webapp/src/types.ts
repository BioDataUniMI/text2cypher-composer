import type { Edge, Node } from "@xyflow/react";

export type Params = Record<string, unknown>;
export type Row = Record<string, unknown>;

export interface Field {
  name: string;
  label: string;
  kind: "text" | "textarea" | "password" | "number" | "boolean" | "select" | "multiselect" | "column" | "model" | "endpoint_model" | "benchmark";
  default: unknown;
  options?: string[];
  placeholder?: string;
  help?: string;
  min?: number;
  max?: number;
  step?: number;
  private?: boolean;
  show_if?: Record<string, string[]>;
}

export interface Widget {
  type: string;
  label: string;
  category: string;
  description: string;
  output: string | null;
  required: string[];
  optional: string[];
  fields: Field[];
  multiple: boolean;
}

export interface Catalog {
  categories: string[];
  widgets: Widget[];
  api_keys: Record<string, boolean>;
  can_run_local_models: boolean;
}

export interface Models {
  groups: { label: string; models: string[] }[];
  errors: string[];
}

export interface Comparison {
  common: number;
  only_a: number[];
  only_b: number[];
  same_order: boolean;
  jaccard: number | null;
  coverage: number | null;
  levenshtein: number;
}

export interface Pipeline {
  generate_id: string;
  node_ids: string[];
  technique: string;
  benchmark: { name: string; limit: number | null; k: number } | null;
  issues: { node_id: string; message: string }[];
  code: string | null;
}

export interface Message {
  role: string;
  content: string;
}

export interface Judgment {
  id: string;
  relevance_score: number;
  useful: boolean;
  reasoning: string;
  kept: boolean;
}

export interface Example {
  id: string;
  question: string;
  cypher: string;
  distance: number | null;
}

type Report = Record<string, unknown>[];

/** `Text2CypherResult`, as serialized by the server. */
export interface Result {
  question: string;
  technique: string;
  model: string;
  cypher: string | null;
  initial_cypher: string | null;
  prompt: Message[];
  prompt_tokens: number | null;
  executed: boolean;
  dry_run: boolean;
  rescue_attempts: number;
  rescue_error_messages: string[];
  rescue_prompts: Message[][];
  execution_error: string | null;
  execution_warnings: string[];
  result: Row[] | null;
  row_count: number | null;
  validation: {
    syntax_valid: boolean;
    syntax_metadata: Report;
    schema_score: number;
    schema_metadata: Report;
    properties_score: number | null;
    properties_metadata: Report;
  } | null;
  schema: string | null;
  retrieved_examples: { examples: Example[]; judgments?: Judgment[] } | null;
  cascade_mode_level: string | null;
  cascade_mode_attempts: number;
  cascade_mode_prompt_tokens: (number | null)[];
  adaptive_rag_level: string | null;
  adaptive_rag_attempts: number;
  adaptive_rag_prompt_tokens: (number | null)[];
  self_verification_passed: boolean | null;
  self_verification_reasoning: string | null;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  changes?: Change[];
  applied?: boolean;
}

/** A setting the assistant proposes to change. */
export interface Change {
  node_id: string;
  field: string;
  value: unknown;
  before: unknown;
  widget: string;
  setting: string;
}

/** What the assistant is told about a pipeline's last run. */
export interface LastResult {
  name: string;
  cypher: string | null;
  error: string | null;
  rows: number | null;
  prompt_tokens: number | null;
  metrics: Record<string, number>;
  stale: boolean;
}

/** The connection saved in the app. The password never reaches the page. */
export interface SavedConnection {
  uri: string;
  username: string;
  database: string;
  has_password: boolean;
  remember: boolean;
}

export interface BenchmarkInfo {
  name: string;
  questions: number;
}

/** One evaluated question. Also has a boolean "pass@j" for every attempt. */
export interface BenchmarkRow extends Row {
  question: string;
  level?: unknown;
  coverage: number;
  jaccard: number;
  jaro_winkler: number;
  levenshtein: number;
  executed: boolean;
  gold_rows: number;
  gold_cypher: string;
  gold_error: string | null;
  generated_cypher: string;
}

export interface BenchmarkRun {
  id: string;
  status: "running" | "done" | "stopped" | "failed";
  error: string | null;
  done: number;
  total: number;
  seconds: number;
  summary: { technique: string; model: string; k: number } | null;
  rows: BenchmarkRow[];
}

/** The last run of one pipeline. `code` tells whether the pipeline has changed since. */
export interface Run {
  code: string | null;
  nodeIds: string[];
  running: boolean;
  seconds?: number;
  result?: Result;
  benchmark?: BenchmarkRun;
  error?: string;
}

export type WidgetNodeType = Node<{ params: Params }, "widget"> & { data: { type: string; params: Params } };
export type Canvas = { nodes: WidgetNodeType[]; edges: Edge[] };

/** The training settings, named as in the library's LoRATrainingConfig. */
export interface LoRA {
  base_model: string;
  load_in_4bit: boolean;
  num_train_epochs: number;
  learning_rate: number;
  lora_r: number;
  lora_alpha: number;
  max_length: number;
  per_device_train_batch_size: number;
  gradient_accumulation_steps: number;
}

/** The Fine-tuning page's form. Numbers are kept as typed, so that they can be empty for a while. */
export interface TuningForm {
  dataset: string;
  testPercent: string;
  name: string;
  lora: Record<string, string | boolean>;
}

export interface FineTuningInfo {
  fields: { name: keyof LoRA; label: string; min: number; max: number; step?: "any"; help?: string }[];
  missing: string[];
  gpu: string | null;
  models: string[];
  defaults: LoRA;
}

export interface Split {
  train: number;
  test: number;
  dropped: number;
}

export interface Training {
  name: string;
  dataset: string;
  examples: number;
  test_benchmark: string | null;
  training: LoRA;
  status: "running" | "done" | "stopped" | "failed";
  phase: string | null;
  error: string | null;
  log: string;
  step: number;
  steps: number;
  seconds: number;
  seconds_left: number | null;
  losses: { step: number; loss: number }[];
  adapter_path: string | null;
}
