// V8's `Math.exp`, `Math.pow`, `Math.atan2`, `Math.cbrt` and `Math.tan` over the arguments the physics modules give them (Node 22,
// the oracle's engine): `exp` of the soft lattice's Gaussian weights and kicks (`soft.ts`: −d²/σ², −25 d), `pow(f, 1.5)` of the
// plastic net's fill (`plastic.ts`), `atan2` of the tear's sectors (`tear.ts`), `cbrt` of a grain's piece side and its drawn size
// (`granular.ts`: n / 300, n), `tan` of the repose angles in degrees (`granular.ts:fillTables`). Inputs from a fixed LCG, as
// `dump_trig.mjs`. Written as little-endian doubles, function after function (`exp`: 6 000 (x, e^x); `pow15`: 2 000 (f, f^1.5);
// `atan2`: 2 000 (y, x, atan2); `cbrt`: 4 000 (n, cbrt n); `tanDeg`: 901 (degrees, radians, tan)), as `dump_trig.mjs`'s. The golden of
// `crates/tp-math/tests/js_math_oracle.rs`: Invariant #14 asks each of them computed as V8 does.
//   node tools/oracle/dump_js_math.mjs [out.bin]
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const out = process.argv[2] ?? fileURLToPath(new URL('../../crates/tp-math/tests/data/js-math.bin', import.meta.url));
mkdirSync(dirname(out), { recursive: true });
let s = 2024;
const rnd = () => (s = (s * 1103515245 + 12345) >>> 0) / 4294967296;
const N = 2000;
const golden = { exp: [], pow15: [], atan2: [], cbrt: [], tanDeg: [] };
for (let i = 0; i < N; i++) {
  // (the soft weights: −d²/σ² with d up to 1 m and σ a lattice cell of 4 to 14 cm; the kicks: −25 d)
  const a = -((rnd() * 1.2) ** 2) / (0.04 + rnd() * 0.1) ** 2,
    b = -25 * rnd() * 1.5,
    c = (rnd() - 0.5) * 60;
  golden.exp.push([a, Math.exp(a)], [b, Math.exp(b)], [c, Math.exp(c)]);
  const f = rnd();
  golden.pow15.push([f, Math.pow(f, 1.5)]);
  const y = (rnd() - 0.5) * 2 * 10 ** (rnd() * 3 - 1),
    x = (rnd() - 0.5) * 2 * 10 ** (rnd() * 3 - 1);
  golden.atan2.push([y, x, Math.atan2(y, x)]);
  const n = Math.floor(rnd() * 2e6) + 1;
  golden.cbrt.push([n, Math.cbrt(n)], [n / 300, Math.cbrt(n / 300)]);
}
for (let d = 0; d <= 900; d++) {
  const r = ((d / 10) * Math.PI) / 180;
  golden.tanDeg.push([d / 10, r, Math.tan(r)]);
}
const flat = Object.values(golden).flat(2);
writeFileSync(out, new Uint8Array(new Float64Array(flat).buffer));
console.log('wrote', out, Object.entries(golden).map(([k, v]) => k + ' ' + v.length).join(', '));
