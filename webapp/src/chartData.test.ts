import { expect, test } from "vitest";
import { buildChart, COUNT, describeColumns, flatten, shorten } from "./chartData";

const auto = (rows: Record<string, unknown>[]) => buildChart(rows, "auto");

test("a single value is a number", () => {
  expect(auto([{ n: 42 }])).toEqual({ type: "number", values: [{ label: "n", value: 42 }] });
});

test("labels with a measure are ranked bars", () => {
  const chart = auto([{ g: "a", n: 1 }, { g: "b", n: 3 }]);
  expect(chart).toMatchObject({ type: "bar", x: "g", y: "n", total: 2 });
  expect(chart.type === "bar" && chart.points.map((p) => p.label)).toEqual(["b", "a"]);
});

test("dates and years become a line, in time order", () => {
  const chart = auto([{ d: "2024-02-01", n: 1 }, { d: "2024-01-01", n: 2 }]);
  expect(chart).toMatchObject({ type: "line", time: true });
  expect(chart.type === "line" && chart.points.map((p) => p.y)).toEqual([2, 1]);
  expect(auto([{ year: 2020, n: 1 }, { year: 2021, n: 2 }])).toMatchObject({ type: "line", time: false });
});

test("Neo4j datetimes with nanoseconds and zone names are dates", () => {
  expect(describeColumns([{ d: "2024-01-01T10:00:00.123456789+01:00[Europe/Rome]" }])[0].kind).toBe("time");
});

test("two measures alone are a scatter, one measure with many rows a histogram", () => {
  expect(auto([{ a: 1, b: 2 }, { a: 2, b: 5 }])).toMatchObject({ type: "scatter", x: "a", y: "b" });
  const chart = auto(Array.from({ length: 100 }, (_, i) => ({ v: i })));
  expect(chart.type === "histogram" && chart.bins.reduce((s, b) => s + b.count, 0)).toBe(100);
});

test("repeated labels are counted, distinct ones aren't charted", () => {
  expect(auto([{ k: "x" }, { k: "x" }, { k: "y" }])).toMatchObject({ type: "bar", y: COUNT, points: [{ y: 2 }, { y: 1 }] });
  expect(auto([{ k: "x" }, { k: "y" }]).type).toBe("none");
  expect(auto([]).type).toBe("none");
});

test("shortened labels keep the part that tells them apart", () => {
  expect(shorten(["microRNA hsa-mir-3648 precursor", "microRNA hsa-mir-6753 precursor"], 12)).toEqual(["…3648 precu…", "…6753 precu…"]);
  expect(shorten(["short", "shorter"], 12)).toEqual(["short", "shorter"]);
  expect(shorten(["a very long label indeed"], 7)).toEqual(["a very…"]);
});

test("identifiers aren't measures", () => {
  expect(describeColumns([{ gene_id: 1, id: 2, "g.geneId": 3, paid: 4 }]).map((c) => c.kind)).toEqual([
    "category", "category", "category", "number",
  ]);
});

test("returned nodes are flattened into their properties", () => {
  expect(flatten([{ g: { name: "TP53", len: 3 }, n: 1 }])).toEqual([{ "g.name": "TP53", "g.len": 3, n: 1 }]);
});

test("a manual type uses the chosen columns and explains what it can't draw", () => {
  const rows = [{ g: "a", n: 1, m: 5 }, { g: "b", n: 3, m: 4 }];
  expect(buildChart(rows, "bar", "g", "m")).toMatchObject({ type: "bar", y: "m" });
  expect(buildChart(rows, "bar", "gone", "gone")).toMatchObject({ type: "bar", x: "g", y: "n" });
  expect(buildChart([{ g: "a" }, { g: "b" }], "scatter").type).toBe("none");
});

test("constant and fractional values still bin", () => {
  for (const rows of [[{ v: 5 }, { v: 5 }], [{ v: 0.1 }, { v: 0.3 }, { v: 0.7 }], [{ v: -3 }, { v: 4 }]]) {
    const chart = buildChart(rows, "histogram");
    expect(chart.type === "histogram" && chart.bins.reduce((s, b) => s + b.count, 0)).toBe(rows.length);
  }
});
