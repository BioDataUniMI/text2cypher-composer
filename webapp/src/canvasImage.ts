import type { Drawing } from "./png";

const NS = "http://www.w3.org/2000/svg";
const FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif";
const LINE = "#b1b1b7";
const MARGIN = 20;

function element(name: string, attributes: Record<string, string | number>, children: (Node | string)[] = []): SVGElement {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, String(v));
  e.append(...children);
  return e;
}

/** The lines a text is broken into on the page, with where they are. */
function lines(e: Element): { text: string; box: DOMRect }[] {
  const node = e.firstChild;
  if (!(node instanceof Text)) return [];
  const out: { text: string; box: DOMRect }[] = [];
  for (const word of node.data.matchAll(/\S+/g)) {
    const range = document.createRange();
    range.setStart(node, word.index);
    range.setEnd(node, word.index + word[0].length);
    const box = range.getBoundingClientRect();
    const last = out.at(-1);
    if (last && Math.abs(last.box.top - box.top) < 2) last.text += ` ${word[0]}`;
    else out.push({ text: word[0], box });
  }
  return out;
}

/** The whole pipeline as shapes and text, without selection or badges, whatever part of it is on screen. */
export function drawCanvas(): Drawing {
  const viewport = document.querySelector<HTMLElement>(".react-flow__viewport");
  const nodes = [...document.querySelectorAll<HTMLElement>(".react-flow__node")];
  if (!viewport || !nodes.length) throw new Error("The canvas is empty.");
  const origin = viewport.getBoundingClientRect();
  const zoom = new DOMMatrix(getComputedStyle(viewport).transform).a;
  const box = (r: DOMRect) => ({ x: (r.x - origin.x) / zoom, y: (r.y - origin.y) / zoom, width: r.width / zoom, height: r.height / zoom });
  const extent = { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity };
  const include = (b: { x: number; y: number; width: number; height: number }) => {
    extent.left = Math.min(extent.left, b.x);
    extent.top = Math.min(extent.top, b.y);
    extent.right = Math.max(extent.right, b.x + b.width);
    extent.bottom = Math.max(extent.bottom, b.y + b.height);
  };

  const shapes: SVGElement[] = [];
  const labels: SVGElement[] = [];
  for (const edge of document.querySelectorAll<SVGGElement>(".react-flow__edge")) {
    const path = edge.querySelector<SVGPathElement>(".react-flow__edge-path");
    if (!path) continue;
    include(path.getBBox());
    shapes.push(element("path", { d: path.getAttribute("d")!, fill: "none", stroke: LINE, "marker-end": "url(#arrow)" }));
    const text = edge.querySelector(".react-flow__edge-text");
    if (!text) continue;
    const b = box(text.getBoundingClientRect());
    const [x, y] = [b.x + b.width / 2, b.y + b.height / 2];
    labels.push(
      element("rect", { x: b.x - 2, y: b.y, width: b.width + 4, height: b.height, fill: "#ffffff" }),
      element("text", { x, y, dy: "0.35em", "text-anchor": "middle", "font-size": 11, fill: "#666666" }, [text.textContent ?? ""]),
    );
  }
  for (const node of nodes) {
    include(box(node.getBoundingClientRect()));
    for (const handle of node.querySelectorAll(".react-flow__handle")) {
      const b = box(handle.getBoundingClientRect());
      shapes.push(element("rect", { x: b.x + 1, y: b.y + 1, width: b.width - 2, height: b.height - 2, rx: 4.5, fill: "#8d8d87", stroke: "#ffffff", "stroke-width": 2 }));
    }
    const disc = node.querySelector<HTMLElement>(".widget-icon")!;
    const style = getComputedStyle(disc);
    const d = box(disc.getBoundingClientRect());
    shapes.push(element("circle", { cx: d.x + d.width / 2, cy: d.y + d.height / 2, r: d.width / 2, fill: style.backgroundColor }));
    const icon = disc.querySelector("svg")!;
    const i = box(icon.getBoundingClientRect());
    shapes.push(element("g", {
      transform: `translate(${i.x} ${i.y}) scale(${i.width / 24})`, fill: "none", stroke: style.color, "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round",
    }, [...icon.children].map((c) => c.cloneNode(true))));
    for (const label of node.querySelectorAll(".widget-label, .widget-caption")) {
      const s = getComputedStyle(label);
      for (const line of lines(label)) {
        const b = box(line.box);
        // lines are centred on the widget
        shapes.push(element("text", { x: d.x + d.width / 2, y: b.y + b.height / 2, dy: "0.35em", "text-anchor": "middle", "font-size": parseFloat(s.fontSize), fill: s.color }, [line.text]));
      }
    }
  }

  const [x, y] = [extent.left - MARGIN, extent.top - MARGIN];
  const [width, height] = [Math.ceil(extent.right - x + MARGIN), Math.ceil(extent.bottom - y + MARGIN)];
  const arrow = element("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, [
    element("path", { d: "M1 1 L9 5 L1 9 Z", fill: LINE }),
  ]);
  const svg = element("svg", { xmlns: NS, width, height, viewBox: `${x} ${y} ${width} ${height}`, "font-family": FONT }, [
    element("defs", {}, [arrow]), element("rect", { x, y, width, height, fill: "#ffffff" }), ...shapes, ...labels,
  ]);
  return { svg: new XMLSerializer().serializeToString(svg), width, height };
}
