import { buildV0Table } from './jirai-kaidan/src/ai/v0';
import { GOAL } from './jirai-kaidan/src/core/rules';
const N = GOAL, K = 13;
const V = buildV0Table();
const idx = (a: number, b: number, k: number, f: number) => ((a * N + b) * K + k) * 2 + f;
const out: any[] = [];
let seed = 12345;
const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
for (let i = 0; i < 6000; i++) {
  const a = Math.floor(rnd() * N), b = Math.floor(rnd() * N), k = Math.floor(rnd() * K), f = Math.floor(rnd() * 2);
  out.push({ a, b, k, f, v: V[idx(a, b, k, f)] });
}
console.log(JSON.stringify(out));
