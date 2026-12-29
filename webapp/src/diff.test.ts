import { expect, test } from "vitest";
import { diff } from "./diff";

const changed = (pieces: { text: string; changed: boolean }[]) => pieces.filter((p) => p.changed).map((p) => p.text);

test("marks what differs and keeps both texts intact", () => {
  const [a, b] = ["RETURN LENGTH(m.Seq) AS n", "RETURN SIZE(m.Seq) AS n LIMIT 10"];
  const [left, right] = diff(a, b);
  expect(left.map((p) => p.text).join("")).toBe(a);
  expect(right.map((p) => p.text).join("")).toBe(b);
  expect(changed(left)).toEqual(["LENGTH"]);
  expect(changed(right)).toEqual(["SIZE", "LIMIT", "10"]);
});

test("line breaks alone aren't a difference", () => {
  const [left, right] = diff("MATCH (n)\nRETURN n", "MATCH (n) RETURN n");
  expect([...changed(left), ...changed(right)]).toEqual([]);
});
