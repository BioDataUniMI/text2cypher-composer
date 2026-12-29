import { Handle, Position, type NodeProps } from "@xyflow/react";
import {
  Bot, ChartColumn, FileChartColumn, FileDown, FileSpreadsheet, Gauge, ListChecks, ClipboardCheck, Code, Columns2, Database, FileText, FolderOpen, Layers, LifeBuoy, MessageCircleQuestion, Cpu, Server,
  Network, Scale, Search, ShieldCheck, Sparkles, Table, TrendingUp, type LucideIcon,
} from "lucide-react";
import { createContext, useContext } from "react";
import type { Widgets } from "./canvas";
import type { WidgetNodeType } from "./types";

const ICONS: Record<string, LucideIcon> = {
  question: MessageCircleQuestion, neo4j: Database, model: Bot, endpoint: Server, local_model: Cpu, dataset: FolderOpen, schema: Network, retriever: Search,
  rag_judge: Scale, generate: Sparkles, rescue: LifeBuoy, cascade: Layers, adaptive_rag: TrendingUp,
  verification: ShieldCheck, prompt_view: FileText, cypher_view: Code, table_view: Table, chart_view: ChartColumn,
  validation_view: ClipboardCheck, compare: Columns2,
  benchmark: ListChecks, metrics_view: Gauge, save_data: FileSpreadsheet, save_chart: FileChartColumn, save_run: FileDown,
};

export type Status = "issue" | "running" | "done" | "stale" | "failed";
const STATUS_TEXT: Record<Status, string> = {
  issue: "Needs attention", running: "Running", done: "Done", stale: "Changed since the last run", failed: "Failed",
};

export const CanvasContext = createContext<{ widgets: Widgets; status: Map<string, Status>; captions: Map<string, string> }>({
  widgets: new Map(), status: new Map(), captions: new Map(),
});

export function WidgetIcon({ type, category }: { type: string; category: string }) {
  const Icon = ICONS[type] ?? Sparkles;
  return <span className={`widget-icon category-${category.toLowerCase()}`}><Icon aria-hidden /></span>;
}

export function WidgetNode({ id, data, selected }: NodeProps<WidgetNodeType>) {
  const { widgets, status, captions } = useContext(CanvasContext);
  const widget = widgets.get(data.type)!;
  const state = status.get(id);
  return (
    <div className={`widget-node ${selected ? "selected" : ""}`}>
      <div className="widget-disc">
        {widget.required.length > 0 && <Handle type="target" position={Position.Left} />}
        <WidgetIcon type={widget.type} category={widget.category} />
        {widget.output && <Handle type="source" position={Position.Right} />}
        {state && <span className={`badge ${state}`} role="img" aria-label={STATUS_TEXT[state]} title={STATUS_TEXT[state]} />}
      </div>
      <div className="widget-label">{widget.label}</div>
      {captions.get(id) && <div className="widget-caption">{captions.get(id)}</div>}
    </div>
  );
}
