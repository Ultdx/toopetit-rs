// V8's Math.sin and Math.cos of many angles, as little-endian doubles (angle, sine, cosine), in sections: random in [−4, 4]; the
// half-angles of every tenth of a degree from −360° to 360° (FBX's Euler); random in [−1e5, 1e5] (the medium reduction); near
// multiples of π/2 up to 2000 (the reduction's extra-precision retries); random beyond 2¹⁹·π/2 (the large reduction).
//   node tools/oracle/dump_trig.mjs <out.bin>
import { writeFileSync } from 'node:fs';

const xs = [], sections = [];
let s = 12345;
const rnd = () => (s = (s * 1103515245 + 12345) >>> 0) / 4294967296;
const section = (name, f) => {
  const from = xs.length;
  f();
  sections.push([name, from, xs.length]);
};
section('small', () => { for (let i = 0; i < 200000; i++) xs.push((rnd() * 2 - 1) * 4 + rnd() * 1e-9); });
section('degrees', () => { for (let d = -3600; d <= 3600; d++) xs.push(((d / 10) * (Math.PI / 180)) / 2); });
section('medium', () => { for (let i = 0; i < 40000; i++) xs.push((rnd() * 2 - 1) * 1e5); });
section('half-pi', () => {
  for (let k = 1; k <= 2000; k++) {
    const x = k * (Math.PI / 2);
    for (const d of [0, 1, -1, 2, -2]) {
      const v = new Float64Array([x]), u = new BigUint64Array(v.buffer);
      u[0] += BigInt(d);
      xs.push(v[0], -v[0]);
    }
  }
});
section('large', () => { for (let i = 0; i < 4000; i++) xs.push((rnd() * 2 - 1) * 10 ** (6 + 3 * rnd())); });
const b = new Float64Array(xs.length * 3);
xs.forEach((x, i) => { b[3 * i] = x; b[3 * i + 1] = Math.sin(x); b[3 * i + 2] = Math.cos(x); });
writeFileSync(process.argv[2], Buffer.from(b.buffer));
console.log(process.version, sections.map(([n, a, z]) => `${n} ${a}..${z}`).join(', '));
