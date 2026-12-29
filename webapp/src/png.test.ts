import { expect, test } from "vitest";
import { withDpi } from "./png";

test("the resolution is written after the header, with a valid checksum", () => {
  const png = Uint8Array.from({ length: 60 }, (_, i) => i);
  const out = withDpi(png, 300);
  expect(out.length).toBe(81);
  expect([...out.subarray(0, 33)]).toEqual([...png.subarray(0, 33)]);
  expect([...out.subarray(54)]).toEqual([...png.subarray(33)]);
  // the chunk every 300 dpi PNG has: 11811 pixels per meter
  expect([...out.subarray(33, 54)].map((b) => b.toString(16).padStart(2, "0")).join("")).toBe("000000097048597300002e2300002e230178a53f76");
});
