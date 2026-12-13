// A character's skin bent (docs/architecture/characters.md): each corner of its surface carried by the parts it belongs to, their poses blended as
// dual quaternions (a blend of matrices loses the elbow's volume as it bends), into metres from the eye and the turn it took.
struct Corner { xy: u32, z: u32, who: u32, weight: u32 };
// A part's motion from the model's rest to now: its turn, and half its shift (m, from the eye) times it.
struct Part { real: vec4f, dual: vec4f };
struct Posed { p: vec3f, q: u32 };
@group(0) @binding(0) var<storage, read> corners: array<Corner>;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(0) @binding(2) var<storage, read_write> posed: array<Posed>;

fn rotateQ(v: vec3f, q: vec4f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
// A turn in 32 bits: the place of its greatest component (made positive) and the three others, 10 bits each (a tenth of a degree).
fn packTurn(q: vec4f) -> u32 {
  let a = abs(q); var big = 0u;
  if (a.y > a.x) { big = 1u; }
  if (a.z > a[big]) { big = 2u; }
  if (a.w > a[big]) { big = 3u; }
  let s = select(q, -q, q[big] < 0.0); var rest = s.yzw;
  if (big == 1u) { rest = s.xzw; } else if (big == 2u) { rest = s.xyw; } else if (big == 3u) { rest = s.xyz; }
  let e = vec3u(clamp(rest * 0.70710678 + 0.5, vec3f(0.0), vec3f(1.0)) * 1023.0 + 0.5);
  return (big << 30u) | (e.x << 20u) | (e.y << 10u) | e.z;
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= arrayLength(&corners)) { return; }
  let c = corners[i];
  // (32nds of a cell of 1 cm)
  let x = vec3f(f32(i32(c.xy << 16u) >> 16u), f32(i32(c.xy) >> 16u), f32(i32(c.z << 16u) >> 16u)) * (0.01 / 32.0);
  let first = parts[c.who & 255u].real;
  var real = vec4f(0.0); var dual = vec4f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let w = f32((c.weight >> (8u * k)) & 255u);
    if (w == 0.0) { continue; }
    let p = parts[(c.who >> (8u * k)) & 255u];
    // (q and -q are one turn: each taken on the first's side)
    let s = select(w, -w, dot(p.real, first) < 0.0);
    real += s * p.real; dual += s * p.dual;
  }
  let l = 1.0 / length(real);
  real *= l; dual *= l;
  let shift = 2.0 * (real.w * dual.xyz - dual.w * real.xyz + cross(real.xyz, dual.xyz));
  posed[i] = Posed(rotateQ(x, real) + shift, packTurn(real));
}
