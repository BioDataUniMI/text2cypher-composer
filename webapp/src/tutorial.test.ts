import { expect, test } from "vitest";
import { place, STEPS } from "./tutorialSteps";

const card = { width: 300, height: 200 };
const view = { width: 1000, height: 700 };

test("the card sits next to its target without covering it", () => {
  expect(place({ x: 400, y: 10, width: 100, height: 30 }, card, view, "below")).toEqual({ x: 300, y: 52 });
  expect(place({ x: 0, y: 50, width: 190, height: 650 }, card, view, "right").x).toBeGreaterThan(190);
  expect(place({ x: 620, y: 50, width: 380, height: 650 }, card, view, "left").x + card.width).toBeLessThan(620);
});

test("the card never leaves the window", () => {
  for (const { side } of STEPS)
    for (const target of [null, { x: 980, y: 690, width: 60, height: 40 }, { x: -50, y: -50, width: 20, height: 20 }]) {
      const { x, y } = place(target, card, view, side);
      expect(x).toBeGreaterThanOrEqual(0);
      expect(y).toBeGreaterThanOrEqual(0);
      expect(x + card.width).toBeLessThanOrEqual(view.width);
      expect(y + card.height).toBeLessThanOrEqual(view.height);
    }
});
