import { useEffect, useRef, useState, type PointerEvent } from "react";
import { niceStep, shorten, type Chart as ChartData } from "./chartData";

const full = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });
const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const formatTick = (v: number, max: number) => (Math.abs(max) >= 10000 ? compact : full).format(v);
const clip = (text: string, max: number) => (text.length > max ? `${text.slice(0, max - 1)}…` : text);

interface Tip { x: number; y: number; title: string; lines: string[] }

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(ref.current!);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

function ticks(min: number, max: number, count = 5): number[] {
  const step = niceStep(max - min, count);
  const start = Math.floor(min / step);
  const end = Math.ceil(max / step - 1e-9);
  return Array.from({ length: Math.max(end, start + 1) - start + 1 }, (_, i) => Number(((start + i) * step).toPrecision(12)));
}

export function Chart({ chart }: { chart: ChartData }) {
  const [ref, width] = useWidth();
  const [tip, setTip] = useState<Tip | null>(null);
  if (chart.type === "none") return <p className="note" ref={ref}>{chart.reason}</p>;
  if (chart.type === "number") {
    return (
      <div className="stats" ref={ref}>
        {chart.values.map((v) => (
          <div key={v.label}><div className="stat-label">{v.label}</div><div className="stat-value">{full.format(v.value)}</div></div>
        ))}
      </div>
    );
  }
  const title =
    chart.type === "histogram" ? `Distribution of ${chart.y}` : chart.type === "scatter" ? `${chart.y} against ${chart.x}` : `${chart.y} by ${chart.x}`;
  return (
    <figure className="chart">
      <figcaption>{title}</figcaption>
      <div className="plot" ref={ref} onPointerLeave={() => setTip(null)}>
        {width > 0 && (chart.type === "bar" ? <Bars chart={chart} width={width} setTip={setTip} /> : <Plane chart={chart} width={width} setTip={setTip} />)}
        {tip && (
          <div className="tip" style={{ left: Math.min(tip.x + 12, Math.max(0, width - 190)), top: tip.y + 12 }}>
            {tip.title && <strong>{clip(tip.title, 80)}</strong>}
            {tip.lines.map((l) => <div key={l}>{l}</div>)}
          </div>
        )}
      </div>
      {chart.type === "bar" && chart.total > chart.points.length && (
        <p className="note">Showing the top {chart.points.length} of {full.format(chart.total)}. The Table widget has them all.</p>
      )}
    </figure>
  );
}

type SetTip = (tip: Tip | null) => void;

function pointer(event: PointerEvent<SVGElement>) {
  const box = event.currentTarget.ownerSVGElement?.getBoundingClientRect() ?? event.currentTarget.getBoundingClientRect();
  return { x: event.clientX - box.left, y: event.clientY - box.top };
}

/** A bar with rounded corners at its data end only. */
function barPath(from: number, to: number, y: number, h: number): string {
  const r = Math.min(4, Math.abs(to - from), h / 2) * Math.sign(to - from);
  const a = Math.abs(r);
  return `M${from},${y}H${to - r}Q${to},${y} ${to},${y + a}V${y + h - a}Q${to},${y + h} ${to - r},${y + h}H${from}Z`;
}

function Bars({ chart, width, setTip }: { chart: Extract<ChartData, { type: "bar" }>; width: number; setTip: SetTip }) {
  const row = 26;
  const longest = Math.max(...chart.points.map((p) => p.label.length));
  const left = Math.min(width * 0.4, longest * 7 + 12);
  const labels = shorten(chart.points.map((p) => p.label), Math.max(4, Math.floor((left - 12) / 7)));
  const min = Math.min(0, ...chart.points.map((p) => p.y));
  const max = Math.max(0, ...chart.points.map((p) => p.y));
  const plotLeft = left + (min < 0 ? 56 : 0);
  const scale = (v: number) => plotLeft + ((v - min) / (max - min || 1)) * Math.max(20, width - plotLeft - 64);
  return (
    <svg width={width} height={chart.points.length * row + 4} role="img" aria-label={`${chart.y} by ${chart.x}`}>
      {chart.points.map((p, i) => (
        <g key={i} className="bar-row" onPointerMove={(e) => setTip({ ...pointer(e), title: p.label, lines: [`${chart.y}: ${full.format(p.y)}`] })}>
          <rect x={0} y={i * row} width={width} height={row} className="hit" />
          <text x={left - 8} y={i * row + row / 2} textAnchor="end" dominantBaseline="central">{labels[i]}</text>
          {p.y !== 0 && <path d={barPath(scale(0), scale(p.y), i * row + 5, row - 10)} className="mark" />}
          <text x={scale(p.y) + (p.y < 0 ? -6 : 6)} y={i * row + row / 2} textAnchor={p.y < 0 ? "end" : "start"} dominantBaseline="central" className="value">
            {formatTick(p.y, max)}
          </text>
        </g>
      ))}
      <line x1={scale(0)} x2={scale(0)} y1={0} y2={chart.points.length * row} className="axis" />
    </svg>
  );
}

function Plane({ chart, width, setTip }: { chart: Extract<ChartData, { type: "line" | "scatter" | "histogram" }>; width: number; setTip: SetTip }) {
  const height = 280;
  const box = { left: 56, right: width - 16, top: 12, bottom: height - 42 };
  const xs = chart.type === "histogram" ? [chart.bins[0].from, chart.bins.at(-1)!.to] : chart.points.map((p) => p.x);
  const ys = chart.type === "histogram" ? chart.bins.map((b) => b.count) : chart.points.map((p) => p.y);
  const bounds = (v: number[]) => [v.reduce((a, b) => Math.min(a, b)), v.reduce((a, b) => Math.max(a, b))];
  const [minX, maxX] = bounds(xs);
  const [minY, maxY] = bounds(ys);
  // lengths must start from zero; positions needn't
  const yTicks = ticks(chart.type === "histogram" ? 0 : minY, maxY);
  const time = chart.type === "line" && chart.time;
  const xCount = Math.max(2, Math.floor(width / 110));
  const xTicks = time || chart.type === "line"
    ? [...new Set(Array.from({ length: xCount }, (_, i) => minX + ((maxX - minX) * i) / (xCount - 1)).map((v) => (time ? v : Math.round(v))))]
    : ticks(minX, maxX, xCount);
  const domain = chart.type === "scatter" ? [xTicks[0], xTicks.at(-1)!] : [minX, maxX];
  const x = (v: number) => box.left + ((v - domain[0]) / (domain[1] - domain[0] || 1)) * (box.right - box.left);
  const y = (v: number) => box.bottom - ((v - yTicks[0]) / (yTicks.at(-1)! - yTicks[0] || 1)) * (box.bottom - box.top);
  const shownX = xTicks.filter((v) => v >= domain[0] - 1e-9 && v <= domain[1] + 1e-9);
  const spansYears = maxX - minX > 3 * 365 * 864e5;
  const xLabel = (v: number) => {
    if (time) return new Date(v).toISOString().slice(0, spansYears ? 7 : 10);
    return chart.type === "line" ? String(v) : formatTick(v, maxX);
  };
  const [active, setActive] = useState<number | null>(null);

  const hover = (event: PointerEvent<SVGRectElement>) => {
    const at = pointer(event);
    if (chart.type === "histogram") {
      const i = chart.bins.findIndex((b) => at.x >= x(b.from) && at.x < x(b.to));
      const b = chart.bins[i];
      setActive(b ? i : null);
      return setTip(b ? { ...at, title: `${full.format(b.from)} to ${full.format(b.to)}`, lines: [`Rows: ${full.format(b.count)}`] } : null);
    }
    let best = -1;
    let distance = chart.type === "line" ? Infinity : 20;
    chart.points.forEach((p, i) => {
      const d = chart.type === "line" ? Math.abs(x(p.x) - at.x) : Math.hypot(x(p.x) - at.x, y(p.y) - at.y);
      if (d < distance) [best, distance] = [i, d];
    });
    const p = chart.points[best];
    setActive(p ? best : null);
    if (!p) return setTip(null);
    const lines = [`${chart.y}: ${full.format(p.y)}`];
    if (chart.type === "scatter") lines.unshift(`${chart.x}: ${full.format(p.x)}`);
    setTip({ x: x(p.x), y: y(p.y), title: p.label, lines });
  };

  return (
    <svg width={width} height={height} role="img" aria-label={chart.type === "histogram" ? `Distribution of ${chart.y}` : `${chart.y} and ${chart.x}`}>
      {yTicks.map((t) => (
        <g key={t}>
          <line x1={box.left} x2={box.right} y1={y(t)} y2={y(t)} className="grid" />
          <text x={box.left - 8} y={y(t)} textAnchor="end" dominantBaseline="central" className="tick">{formatTick(t, maxY)}</text>
        </g>
      ))}
      {shownX.map((t, i) => (
        <text key={t} x={x(t)} y={box.bottom + 16} className="tick" textAnchor={i === 0 ? "start" : i === shownX.length - 1 ? "end" : "middle"}>{xLabel(t)}</text>
      ))}
      <text x={(box.left + box.right) / 2} y={height - 6} textAnchor="middle" className="tick">{chart.type === "histogram" ? chart.y : chart.x}</text>
      {chart.type === "histogram" && chart.bins.map((b, i) => {
        const w = Math.max(1, x(b.to) - x(b.from) - 2);
        const h = box.bottom - y(b.count);
        const r = Math.min(4, h, w / 2);
        return h > 0 && (
          <path key={b.from} className={`mark ${active !== null && active !== i ? "dim" : ""}`}
            d={`M${x(b.from) + 1},${box.bottom}v${-(h - r)}q0,${-r} ${r},${-r}h${w - 2 * r}q${r},0 ${r},${r}v${h - r}Z`} />
        );
      })}
      {chart.type === "line" && <polyline className="line" points={chart.points.map((p) => `${x(p.x)},${y(p.y)}`).join(" ")} />}
      {chart.type === "line" && active !== null && chart.points[active] && (
        <line x1={x(chart.points[active].x)} x2={x(chart.points[active].x)} y1={box.top} y2={box.bottom} className="axis" />
      )}
      {chart.type !== "histogram" && chart.points.map((p, i) =>
        (chart.type === "scatter" || chart.points.length <= 30 || active === i) && (
          <circle key={i} cx={x(p.x)} cy={y(p.y)} r={active === i ? 6 : 4} className="dot" />
        ))}
      <line x1={box.left} x2={box.right} y1={box.bottom} y2={box.bottom} className="axis" />
      <rect x={box.left - 8} y={0} width={box.right - box.left + 16} height={box.bottom} className="hit" onPointerMove={hover} onPointerLeave={() => setActive(null)} />
    </svg>
  );
}
