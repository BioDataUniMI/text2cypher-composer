import type { ReactNode } from "react";

const inline = (text: string): ReactNode[] =>
  text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith("`") && part.length > 2 ? <code key={i}>{part.slice(1, -1)}</code>
      : part.startsWith("**") && part.length > 4 ? <strong key={i}>{part.slice(2, -2)}</strong>
        : part,
  );

/** The little Markdown models use in short answers. Anything else, HTML included, stays plain text. */
export function Markdown({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  text.split(/```[^\n]*\n?/).forEach((chunk, i) => {
    if (i % 2) {
      blocks.push(<pre key={i}>{chunk.trimEnd()}</pre>);
      return;
    }
    let items: ReactNode[] = [];
    let ordered = false;
    let start = 1;
    const flush = (key: string) => {
      if (items.length) blocks.push(ordered ? <ol key={key} start={start}>{items}</ol> : <ul key={key}>{items}</ul>);
      items = [];
    };
    chunk.split("\n").forEach((line, j) => {
      const key = `${i}-${j}`;
      const item = line.match(/^\s*(?:[-*•]|(\d+)[.)])\s+(.*)/);
      if (item) {
        if (items.length && ordered !== !!item[1]) flush(`${key}-list`);
        if (!items.length) [ordered, start] = [!!item[1], Number(item[1] ?? 1)];
        items.push(<li key={key}>{inline(item[2])}</li>);
      } else if (line.trim()) {
        flush(`${key}-list`);
        const heading = line.match(/^#+\s+(.*)/);
        blocks.push(<p key={key}>{heading ? <strong>{inline(heading[1])}</strong> : inline(line)}</p>);
      }
    });
    flush(`${i}-end`);
  });
  return <>{blocks}</>;
}
