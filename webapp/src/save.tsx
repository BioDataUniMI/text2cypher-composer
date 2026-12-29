import { createRoot } from "react-dom/client";
import { benchmarkReport, benchmarkExcel, excel } from "./api";
import { Chart } from "./Chart";
import { buildChart, flatten } from "./chartData";
import { metricRows } from "./metrics";
import { download, toCsv } from "./Results";
import type { Params, Row, Run } from "./types";

const STYLES = ["fill", "stroke", "stroke-width", "stroke-linejoin", "stroke-linecap", "opacity", "font-size", "font-family", "font-weight", "font-variant-numeric"];
const TITLE = 34;

/** Draw the result's chart out of sight and return it as a self-contained SVG. */
async function chartSvg(rows: Row[]): Promise<{ svg: string; width: number; height: number }> {
  const chart = buildChart(flatten(rows), "auto");
  if (chart.type === "none") throw new Error(`There is no chart to save. ${chart.reason}`);
  if (chart.type === "number") throw new Error("The result is a single number: save it with Save data.");
  const host = document.createElement("div");
  host.style.cssText = "position:fixed;left:-10000px;top:0;width:900px";
  document.body.append(host);
  const root = createRoot(host);
  try {
    root.render(<Chart chart={chart} />);
    for (let i = 0; i < 100 && !host.querySelector("svg"); i++) await new Promise((r) => setTimeout(r, 20));
    const source = host.querySelector("svg");
    if (!source) throw new Error("The chart couldn't be drawn.");
    const copy = source.cloneNode(true) as SVGSVGElement;
    const originals = source.querySelectorAll<SVGElement>("*");
    copy.querySelectorAll<SVGElement>("*").forEach((el, i) => {
      const style = getComputedStyle(originals[i]);
      for (const name of STYLES) el.style.setProperty(name, style.getPropertyValue(name));
      el.removeAttribute("class");
    });
    const [width, height] = [source.width.baseVal.value, source.height.baseVal.value + TITLE];
    const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
    title.textContent = host.querySelector("figcaption")?.textContent ?? "";
    title.setAttribute("style", "font: 600 15px system-ui, sans-serif; fill: #191919");
    title.setAttribute("x", "8");
    title.setAttribute("y", "20");
    const plot = document.createElementNS("http://www.w3.org/2000/svg", "g");
    plot.setAttribute("transform", `translate(0 ${TITLE})`);
    plot.append(...copy.childNodes);
    const background = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    background.setAttribute("width", "100%");
    background.setAttribute("height", "100%");
    background.setAttribute("fill", "#ffffff");
    copy.append(background, title, plot);
    copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    copy.setAttribute("height", String(height));
    return { svg: new XMLSerializer().serializeToString(copy), width, height };
  } finally {
    root.unmount();
    host.remove();
  }
}

async function toPng({ svg, width, height }: { svg: string; width: number; height: number }): Promise<Blob> {
  const image = new Image();
  image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  await image.decode();
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [width * 2, height * 2]; // sharp on dense screens and in print
  canvas.getContext("2d")!.drawImage(image, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("The image couldn't be created."))), "image/png"));
}

/** Download what a Save widget asks for. Throws, with the reason, when there is nothing to save. */
export async function saveResult(type: string, params: Params, run: Run, name: string, pipeline: string): Promise<string> {
  const { result, benchmark } = run;
  if (run.running) throw new Error("Wait for the run to end.");
  if (!result && !benchmark?.rows.length) throw new Error("There is no result to save yet.");
  const format = String(params.format ?? { save_data: "csv", save_chart: "png", save_run: "json" }[type]);
  const base = (String(params.filename ?? "").trim() || name).replace(/[\\/:*?"<>|]/g, "_");
  const file = `${base}.${format}`;
  const json = (value: unknown) => download(file, JSON.stringify(value, null, 2), "application/json");

  if (type === "save_run") {
    json({
      saved_at: new Date().toISOString(),
      name,
      pipeline: JSON.parse(pipeline),
      python: run.code,
      seconds: run.seconds ?? benchmark?.seconds,
      ...(benchmark ? { benchmark: { ...benchmark, rows: await benchmarkReport(benchmark.id) } } : { result }),
    });
    return file;
  }
  const rows = benchmark ? metricRows(benchmark) : result!.result;
  if (!rows) throw new Error(result!.dry_run ? "Only the prompt was built: there are no rows to save." : "The query failed: there are no rows to save.");
  if (type === "save_chart") {
    const chart = await chartSvg(rows);
    download(file, format === "svg" ? chart.svg : await toPng(chart), "image/svg+xml");
  } else if (benchmark) {
    if (format === "xlsx") download(file, await benchmarkExcel(benchmark.id), "");
    else {
      const full = await benchmarkReport(benchmark.id);
      if (format === "json") json(full);
      else download(file, toCsv(full), "text/csv");
    }
  } else if (format === "xlsx") download(file, await excel(flatten(rows)), "");
  else if (format === "json") json(rows);
  else download(file, toCsv(flatten(rows)), "text/csv");
  return file;
}
