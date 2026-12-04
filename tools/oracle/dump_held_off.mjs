// The oracle's `holdOff` (`held-off.ts`, session 104: velocity/v1's `contacts`), a pure function over plain data, on 300 groups made from
// a fixed sequence: 1 to 6 bodies each, a chain of joints (pivots, some hinges), 0 to 3 contacts a body (walls, floors, ceilings, in or
// short of their gap), each option set (the defaults, others, a step with its tall-wall test given as a fixed function of the point),
// `dt` 1/60 and 1/120. Each group's input and its bodies' velocities after, and the counts. The golden of the port's
// `crates/tp-physics/tests/held_off_oracle.rs`, `crates/tp-physics/tests/data/held-off.json`.
//   node tools/oracle/dump_held_off.mjs
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';

const oracle = 'C:/Development/Projects/test-voxel-engine/';
const { holdOff, HOLD_DEFAULTS } = await import(pathToFileURL(oracle + 'src/adapters/rapier/held-off.js').href);
const dir = fileURLToPath(new URL('../../crates/tp-physics/tests/data/', import.meta.url));
mkdirSync(dir, { recursive: true });

let seed = 20261202;
const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
const range = (a, b) => a + (b - a) * rnd();
const unit = (v) => {
  const l = Math.hypot(...v);
  return v.map((x) => x / l);
};
// (the tall-wall test: a fixed function of the point, the same in the port's test)
const tall = (x, y, z, fx, fz) => Math.floor(x * 100 + z * 100 + y * 10) % 2 === 0;
const OPTIONS = [HOLD_DEFAULTS, { ...HOLD_DEFAULTS, keep: 0.002, out: 1 }, { ...HOLD_DEFAULTS, turn: 5 }, { ...HOLD_DEFAULTS, step: 0.3 }, { ...HOLD_DEFAULTS, floorKeep: 0.005, step: 0.15 }];
const cases = [];
for (let g = 0; g < 300; g++) {
  const n = 1 + Math.floor(rnd() * 6),
    group = [];
  for (let i = 0; i < n; i++) {
    const up = i === 0 ? -1 : rnd() < 0.15 ? -1 : Math.floor(rnd() * i),
      c = [range(-1, 1), range(0, 1.8), range(-1, 1)],
      contacts = [],
      depths = [];
    const nc = Math.floor(rnd() * 4);
    for (let k = 0; k < nc; k++) {
      const kind = rnd(),
        nrm = kind < 0.5 ? unit([range(-1, 1), range(-0.3, 0.3), range(-1, 1)]) : kind < 0.85 ? unit([range(-0.2, 0.2), 1, range(-0.2, 0.2)]) : unit([range(-0.2, 0.2), -1, range(-0.2, 0.2)]);
      contacts.push(c[0] + range(-0.2, 0.2), c[1] + range(-0.3, 0.3), c[2] + range(-0.2, 0.2), ...nrm);
      depths.push(range(-0.03, 0.012));
    }
    group.push({
      m: range(0.3, 12),
      c,
      v: [range(-3, 3), range(-3, 3), range(-3, 3)],
      w: [range(-8, 8), range(-8, 8), range(-8, 8)],
      up,
      pivot: up >= 0 ? [c[0] + range(-0.3, 0.3), c[1] + range(-0.3, 0.3), c[2] + range(-0.3, 0.3)] : null,
      hinge: up >= 0 && rnd() < 0.3 ? unit([range(-1, 1), range(-1, 1), range(-1, 1)]) : null,
      contacts: nc ? contacts : null,
      depths: nc ? depths : null,
    });
  }
  const o = OPTIONS[g % OPTIONS.length],
    dt = g % 7 === 3 ? 1 / 120 : 1 / 60,
    lowest = Math.min(...group.map((b) => b.c[1])) - 0.1;
  const input = structuredClone(group);
  const run = group.map((b) => ({ ...b, contacts: b.contacts && Float64Array.from(b.contacts), depths: b.depths && Float64Array.from(b.depths) }));
  const stats = { contacts: 0, bounded: 0, shared: 0, turned: 0, whole: 0, steps: 0 };
  holdOff(run, dt, o, stats, lowest, o.step > 0 ? tall : null);
  cases.push({ input, options: o, dt, lowest, out: run.map((b) => ({ v: b.v, w: b.w })), stats });
}
writeFileSync(dir + 'held-off.json', JSON.stringify(cases));
const total = cases.reduce((s, c) => ({ bounded: s.bounded + c.stats.bounded, shared: s.shared + c.stats.shared, turned: s.turned + c.stats.turned, whole: s.whole + c.stats.whole, steps: s.steps + c.stats.steps }), { bounded: 0, shared: 0, turned: 0, whole: 0, steps: 0 });
console.log('held-off.json', cases.length, 'groups', JSON.stringify(total));
