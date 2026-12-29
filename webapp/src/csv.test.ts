import { expect, test } from "vitest";
import { csvCell } from "./Results";

test("CSV cells are quoted when needed", () => {
  expect(["plain", 'say "hi", you', "two\nlines", null, 3, true, ["a", "b"]].map(csvCell)).toEqual([
    "plain", '"say ""hi"", you"', '"two\nlines"', "", "3", "true", '"[""a"",""b""]"',
  ]);
});

test("text can't become a spreadsheet formula, negative numbers stay numbers", () => {
  expect(csvCell("=1+1")).toBe("'=1+1");
  expect(csvCell("@cmd")).toBe("'@cmd");
  expect(csvCell(-5)).toBe("-5");
});
