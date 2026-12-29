import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { Markdown } from "./markdown";

const html = (text: string) => renderToStaticMarkup(<Markdown text={text} />);

test("the usual formatting is shown", () => {
  expect(html("Use **Run** and `k`:\n1. one\n2. two\n- x")).toBe("<p>Use <strong>Run</strong> and <code>k</code>:</p><ol start=\"1\"><li>one</li><li>two</li></ol><ul><li>x</li></ul>");
  expect(html("```cypher\nMATCH (n)\nRETURN n\n```\nDone")).toBe("<pre>MATCH (n)\nRETURN n</pre><p>Done</p>");
});

test("HTML in an answer is never interpreted", () => {
  expect(html("<img src=x onerror=alert(1)>")).toBe("<p>&lt;img src=x onerror=alert(1)&gt;</p>");
});
