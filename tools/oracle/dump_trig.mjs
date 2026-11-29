import { writeFileSync } from 'node:fs';
// angles: random in [-4, 4], plus the half-angles of whole and tenth degrees (FBX's Euler)
const xs = [];
let s = 12345;
const rnd = () => ((s = (s * 1103515245 + 12345) >>> 0) / 4294967296);
for (let i = 0; i < 200000; i++) xs.push((rnd() * 2 - 1) * 4 + rnd() * 1e-9);
for (let d = -3600; d <= 3600; d++) xs.push(((d / 10) * (Math.PI / 180)) / 2);
const b = new Float64Array(xs.length * 3);
xs.forEach((x, i) => { b[3 * i] = x; b[3 * i + 1] = Math.sin(x); b[3 * i + 2] = Math.cos(x); });
writeFileSync(process.argv[2], Buffer.from(b.buffer));
console.log(process.version, xs.length);
