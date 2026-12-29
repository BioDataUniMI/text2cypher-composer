export interface Piece {
  text: string;
  changed: boolean;
}

const tokenize = (text: string) => text.match(/\w+|\s+|[^\w\s]/g) ?? [];
const isSpace = (t: string) => /^\s+$/.test(t);

/** Word-by-word difference of two queries: each side's text, with what the other lacks marked. */
export function diff(a: string, b: string): [Piece[], Piece[]] {
  const [x, y] = [tokenize(a), tokenize(b)];
  const same = (i: number, j: number) => x[i] === y[j] || (isSpace(x[i]) && isSpace(y[j]));
  // common[i][j]: length of the longest common subsequence of x from i and y from j
  const common = Array.from({ length: x.length + 1 }, () => new Uint32Array(y.length + 1));
  for (let i = x.length - 1; i >= 0; i--) {
    for (let j = y.length - 1; j >= 0; j--) {
      common[i][j] = same(i, j) ? common[i + 1][j + 1] + 1 : Math.max(common[i + 1][j], common[i][j + 1]);
    }
  }
  const [left, right]: [Piece[], Piece[]] = [[], []];
  const push = (side: Piece[], text: string, changed: boolean) => {
    const previous = side.at(-1);
    const marked = changed && !isSpace(text);
    if (previous?.changed === marked) previous.text += text;
    else side.push({ text, changed: marked });
  };
  let [i, j] = [0, 0];
  while (i < x.length || j < y.length) {
    if (i < x.length && j < y.length && same(i, j)) {
      push(left, x[i++], false);
      push(right, y[j++], false);
    } else if (j >= y.length || (i < x.length && common[i + 1][j] >= common[i][j + 1])) push(left, x[i++], true);
    else push(right, y[j++], true);
  }
  return [left, right];
}
