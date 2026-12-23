// A character's cloth (docs/architecture/characters.md): a small grid of nodes hung from a part of its wearer, stepped at each image (`simulate`), then each
// corner of its surface carried by the grid (`drape`), as skin_pose.wgsl leaves a skin's. Nothing of it is read back.
struct Capsule { a0: vec4f, b0: vec4f, a1: vec4f, b1: vec4f };
struct Cloth {
  // its nodes around (or across) and down, topology (0 sheet, 1 loop, 2 strands), its substeps in this image
  grid: vec4i,
  // a substep (s), what is left of its speed after one, how much of a stretch is taken back at a pass, the share of the way back to its shape in one
  step: vec4f,
  // the wind (m/s) and how much it takes hold of it
  wind: vec4f,
  // where the carrying part was at the last image less where it is (m: the nodes are told from it), and the share of its move they are carried along
  shift: vec4f,
  // the height of the ground under it, its half thickness (m), how many capsules, 1: laid at rest first (its first image, its wearer moved elsewhere)
  more: vec4f,
  // the carrying part: its turn and the place of the model's corner, at the last image and now; then from the eye
  turn0: vec4f, at0: vec4f, turn1: vec4f, at1: vec4f, eye: vec4f,
  capsules: array<Capsule, 16>,
  // per node of its first row, how far the skin it is sewn to had taken it from its place on the carrying part (m, in it), at the last image and now
  lean: array<array<vec4f, 2>, 64>,
};
// At rest, in metres of the model's box: its place (w: how far down its column), out of its wearer.
struct Rest { at: vec4f, out: vec4f };
struct Node { at: vec4f, speed: vec4f };
@group(0) @binding(0) var<uniform> C: Cloth;
@group(0) @binding(1) var<storage, read> rest: array<Rest>;
// Per node and capsule, how far over the limb it stays (m).
@group(0) @binding(2) var<storage, read> clear: array<f32>;
@group(0) @binding(3) var<storage, read_write> nodes: array<Node>;

fn rotateQ(v: vec3f, q: vec4f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
fn backQ(v: vec3f, q: vec4f) -> vec3f { return rotateQ(v, vec4f(-q.xyz, q.w)); }

// ---- the simulation: position-based, every node's corrections averaged (Jacobi), in one workgroup

const MOST: i32 = 512;
var<workgroup> now: array<vec3f, MOST>;
var<workgroup> next: array<vec3f, MOST>;

fn index(i: i32, j: i32) -> i32 {
  let n = C.grid.x;
  if (j < 0 || j >= C.grid.y) { return -1; }
  if (C.grid.z != 1 && (i < 0 || i >= n)) { return -1; }
  return (i + n) % n + n * j;
}
// What the thread between nodes k and o asks of k: its own half of the correction (all of it when o is carried).
fn pull(k: i32, o: i32, hold: f32, sum: ptr<function, vec4f>) {
  if (o < 0) { return; }
  let d = now[o] - now[k]; let l = max(length(d), 1e-6);
  let l0 = length(rest[o].at.xyz - rest[k].at.xyz);
  let w = select(0.5, 1.0, o < C.grid.x);
  *sum += vec4f(d * ((l - l0) / l * w), 1.0) * hold;
}
// Move a node and its velocity between the same two poses as its pins and capsules.
// This precedes the velocity baseline so riding along adds no fictitious impulse.
fn carry(k: i32, fromAt: vec3f, fromTurn: vec4f, toAt: vec3f, toTurn: vec4f) {
  let p = now[k]; let v = nodes[k].speed.xyz;
  let carried = rotateQ(backQ(p - fromAt, fromTurn), toTurn) + toAt;
  now[k] = mix(p, carried, C.shift.w);
  nodes[k].speed = vec4f(mix(v, rotateQ(backQ(v, fromTurn), toTurn), C.shift.w), 0.0);
}
// (as many at work as a workgroup may have: they wait for each other at every pass)
@compute @workgroup_size(256) fn simulate(@builtin(local_invocation_index) me: u32) {
  let n = C.grid.x * C.grid.y; let first = i32(me);
  let steps = C.grid.w; let dt = C.step.x; let capsules = i32(C.more.z);
  let laid = C.more.w > 0.5;
  if (laid) {
    for (var k = first; k < n; k += 256) { now[k] = rotateQ(rest[k].at.xyz, C.turn1) + C.at1.xyz; nodes[k].speed = vec4f(0.0); }
  } else {
    for (var k = first; k < n; k += 256) {
      // Changing the local origin happens once, including a frame with no simulation time.
      now[k] = nodes[k].at.xyz + C.shift.xyz;
      if (steps == 0) { carry(k, C.at0.xyz, C.turn0, C.at1.xyz, C.turn1); }
    }
  }
  let endTurn = select(C.turn1, -C.turn1, dot(C.turn0, C.turn1) < 0.0);
  var beforeAt = C.at0.xyz; var beforeTurn = C.turn0;
  for (var s = 0; s < steps; s++) {
    let f = f32(s + 1) / f32(steps);
    let turn = normalize(mix(C.turn0, endTurn, f)); let at = mix(C.at0.xyz, C.at1.xyz, f);
    if (!laid) {
      for (var k = first; k < n; k += 256) { carry(k, beforeAt, beforeTurn, at, turn); }
      beforeAt = at; beforeTurn = turn;
    }
    // The same invocation owns each node up to this first read of its neighbours.
    workgroupBarrier();
    for (var k = first; k < n; k += 256) {
      let p = now[k];
      nodes[k].at = vec4f(p, 0.0);
      if (k < C.grid.x) { next[k] = rotateQ(rest[k].at.xyz + mix(C.lean[k][0].xyz, C.lean[k][1].xyz, f), turn) + at; continue; }
      // (the air against it, by how much it faces it)
      let i = k % C.grid.x; let j = k / C.grid.x;
      let l = index(i - 1, j); let r = index(i + 1, j); let d = index(i, j + 1);
      let side = now[select(r, k, r < 0)] - now[select(l, k, l < 0)]; let fall = now[select(d, k, d < 0)] - now[k - C.grid.x];
      let face = normalize(cross(side, fall) + vec3f(0.0, 1e-9, 0.0));
      var v = nodes[k].speed.xyz;
      let gust = 1.0 + 0.6 * sin(dot(p, vec3f(3.1, 2.3, 2.7)) + C.wind.w * 5.0) * sin(dot(p, vec3f(-1.9, 3.7, 1.3)) + C.wind.w * 3.1);
      let air = C.wind.xyz * gust - v;
      var a = face * clamp(dot(air, face), -8.0, 8.0) * C.eye.w;
      if (C.grid.z == 2) {
        // A strand catches air across its tangent regardless of the adjacent strands.
        let crossFlow = air - fall * (dot(air, fall) / max(dot(fall, fall), 1e-10));
        a = crossFlow * min(1.0, 8.0 / max(length(crossFlow), 1e-5)) * C.eye.w;
      }
      a.y -= 9.81;
      v += a * dt;
      // (and back toward its shape, less the farther down it hangs)
      let shape = rotateQ(rest[k].at.xyz, turn) + at;
      next[k] = p + v * dt;
      next[k] += (shape - next[k]) * C.step.w * (1.0 - 0.6 * f32(j) / f32(C.grid.y - 1));
    }
    workgroupBarrier();
    // (what the limbs pushed it by, this substep: it goes where they push it, it is not thrown)
    var pushed = array<vec3f, 2>();
    for (var pass_ = 0; pass_ < 3; pass_++) {
      for (var k = first; k < n; k += 256) { now[k] = next[k]; }
      workgroupBarrier();
      for (var k = first; k < n; k += 256) {
        if (k < C.grid.x) { continue; }
        let i = k % C.grid.x; let j = k / C.grid.x;
        var sum = vec4f(0.0);
        if (C.grid.z == 2) {
          // No edge or diagonal to another column: each tip can swing separately.
          pull(k, index(i, j - 1), 1.0, &sum); pull(k, index(i, j + 1), 1.0, &sum);
          pull(k, index(i, j - 2), 0.3, &sum); pull(k, index(i, j + 2), 0.3, &sum);
        } else {
          // (along its threads, across them, and over two: its folds)
          pull(k, index(i - 1, j), 1.0, &sum); pull(k, index(i + 1, j), 1.0, &sum); pull(k, index(i, j - 1), 1.0, &sum); pull(k, index(i, j + 1), 1.0, &sum);
          pull(k, index(i - 1, j - 1), 0.5, &sum); pull(k, index(i + 1, j - 1), 0.5, &sum); pull(k, index(i - 1, j + 1), 0.5, &sum); pull(k, index(i + 1, j + 1), 0.5, &sum);
          pull(k, index(i - 2, j), 0.3, &sum); pull(k, index(i + 2, j), 0.3, &sum); pull(k, index(i, j - 2), 0.3, &sum); pull(k, index(i, j + 2), 0.3, &sum);
        }
        var p = now[k] + sum.xyz / max(sum.w, 1.0) * (1.6 * C.step.z);
        // (never farther from where its column is carried than the column is long)
        let top = now[i]; let reach = p - top; let away = length(reach); let long = rest[k].at.w * 1.03;
        if (away > long) { p = top + reach * (long / away); }
        // (off the limbs: out of each by its own way, or by the cloth's own outside where it went through)
        let out = rotateQ(rest[k].out.xyz, turn); let free = p;
        for (var c = 0; c < capsules; c++) {
          let q = C.capsules[c]; let a = mix(q.a0.xyz, q.a1.xyz, f); let ab = mix(q.b0.xyz, q.b1.xyz, f) - a;
          let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-9), 0.0, 1.0);
          let off = p - a - ab * t; let gap = length(off); let least = mix(q.a1.w, q.b1.w, t) + clear[k * capsules + c];
          if (gap < least) {
            var way = off / max(gap, 1e-6);
            let wrong = dot(way, out);
            // (a strand has no inside: across a lock deeper than it is wide, `out` points along the limb's side, and sent it round to the other one and back)
            if (C.grid.z == 2) { way = select(way, out, gap < 1e-4); }
            else if (wrong < 0.0) { way = normalize(way - 1.9 * wrong * out + 1e-4 * out); }
            p = a + ab * t + way * least;
          }
        }
        p.y = max(p.y, C.more.x);
        pushed[k >> 8u] += p - free;
        next[k] = p;
      }
      workgroupBarrier();
    }
    for (var k = first; k < n; k += 256) {
      var v = (next[k] - nodes[k].at.xyz) / dt * C.step.y;
      // (of the speed a push gave it, a fifth is left: at rest on a limb, none, in or out)
      let push = pushed[k >> 8u]; let by = length(push);
      if (by > 1e-7) { let way = push / by; v -= way * clamp(dot(v, way), 0.0, 0.8 * by / dt); }
      // (no faster than 12 m/s: thrown by a jump of its wearer)
      nodes[k].speed = vec4f(v * min(1.0, 12.0 / max(length(v), 1e-6)), 0.0);
      now[k] = next[k];
    }
  }
  for (var k = first; k < n; k += 256) { nodes[k].at = vec4f(now[k], 0.0); if (C.more.w > 0.5) { nodes[k].speed = vec4f(0.0); } }
}

// ---- its surface: each corner where the grid's smooth sheet (a cubic B-spline over its nodes) carries it from where it was at rest

struct Corner { at: vec3f, u: f32, v: f32, a: f32, b: f32, c: f32 };
struct Posed { p: vec3f, q: u32 };
@group(0) @binding(4) var<storage, read> corners: array<Corner>;
@group(0) @binding(5) var<storage, read_write> posed: array<Posed>;
@group(0) @binding(6) var<storage, read> draped: array<Node>;

// A turn in 32 bits (skin_pose.wgsl: packTurn).
fn packTurn(q: vec4f) -> u32 {
  let a = abs(q); var big = 0u;
  if (a.y > a.x) { big = 1u; }
  if (a.z > a[big]) { big = 2u; }
  if (a.w > a[big]) { big = 3u; }
  let s = select(q, -q, q[big] < 0.0); var left = s.yzw;
  if (big == 1u) { left = s.xzw; } else if (big == 2u) { left = s.xyw; } else if (big == 3u) { left = s.xyz; }
  let e = vec3u(clamp(left * 0.70710678 + 0.5, vec3f(0.0), vec3f(1.0)) * 1023.0 + 0.5);
  return (big << 30u) | (e.x << 20u) | (e.y << 10u) | e.z;
}
// The turn whose axes are the columns of m.
fn turnOf(m: mat3x3f) -> vec4f {
  let t = m[0].x + m[1].y + m[2].z;
  if (t > 0.0) { let s = sqrt(t + 1.0) * 2.0; return vec4f((m[1].z - m[2].y) / s, (m[2].x - m[0].z) / s, (m[0].y - m[1].x) / s, 0.25 * s); }
  if (m[0].x > m[1].y && m[0].x > m[2].z) { let s = sqrt(1.0 + m[0].x - m[1].y - m[2].z) * 2.0; return vec4f(0.25 * s, (m[1].x + m[0].y) / s, (m[2].x + m[0].z) / s, (m[1].z - m[2].y) / s); }
  if (m[1].y > m[2].z) { let s = sqrt(1.0 + m[1].y - m[0].x - m[2].z) * 2.0; return vec4f((m[1].x + m[0].y) / s, 0.25 * s, (m[2].y + m[1].z) / s, (m[2].x - m[0].z) / s); }
  let s = sqrt(1.0 + m[2].z - m[0].x - m[1].y) * 2.0; return vec4f((m[2].x + m[0].z) / s, (m[2].y + m[1].z) / s, 0.25 * s, (m[0].y - m[1].x) / s);
}
// The weights of four nodes in a row at f between the middle two, and of their slope.
fn bend(f: f32) -> vec4f { let g = 1.0 - f; return vec4f(g * g * g, 3.0 * f * f * f - 6.0 * f * f + 4.0, 3.0 * g * g * g - 6.0 * g * g + 4.0, f * f * f) / 6.0; }
fn slope(f: f32) -> vec4f { let g = 1.0 - f; return vec4f(-g * g, 3.0 * f * f - 4.0 * f, -3.0 * g * g + 4.0 * g, f * f) * 0.5; }
struct Sheet { at: vec3f, axes: mat3x3f };
fn frameOf(at: vec3f, su: vec3f, sv: vec3f) -> Sheet {
  let x = normalize(su); let z = normalize(cross(su, sv));
  return Sheet(at, mat3x3f(x, cross(z, x), z));
}
@compute @workgroup_size(64) fn drape(@builtin(global_invocation_id) g: vec3u) {
  let k = g.x;
  if (k >= arrayLength(&corners)) { return; }
  let c = corners[k]; let nu = C.grid.x; let nv = C.grid.y;
  // (past its first and last rows, the sheet goes on straight)
  let u = floor(c.u); let v0 = clamp(c.v, 0.0, f32(nv - 1)); let v = min(floor(v0), f32(nv - 2)); let over = c.v - v0;
  let bu = bend(c.u - u); let du = slope(c.u - u); let bv = bend(v0 - v); let dv = slope(v0 - v);
  var r = vec3f(0.0); var ru = vec3f(0.0); var rv = vec3f(0.0); var p = vec3f(0.0); var pu = vec3f(0.0); var pv = vec3f(0.0);
  for (var b = 0; b < 4; b++) {
    for (var a = 0; a < 4; a++) {
      // (an end's node mirrored past it: a straight edge)
      var i = i32(u) + a - 1; var j = i32(v) + b - 1; var i2 = i; var j2 = j;
      if (C.grid.z == 1) { i = (i + nu) % nu; i2 = i; } else if (i < 0) { i = 0; i2 = 1; } else if (i >= nu) { i = nu - 1; i2 = nu - 2; }
      if (j < 0) { j = 0; j2 = 1; } else if (j >= nv) { j = nv - 1; j2 = nv - 2; } else { j2 = j; }
      let n = i + nu * j; var at = rest[n].at.xyz; var now_ = draped[n].at.xyz;
      if (i2 != i || j2 != j) { let m = i2 + nu * j2; at = 2.0 * at - rest[m].at.xyz; now_ = 2.0 * now_ - draped[m].at.xyz; }
      let w = bu[a] * bv[b]; let wu = du[a] * bv[b]; let wv = bu[a] * dv[b];
      r += at * w; ru += at * wu; rv += at * wv; p += now_ * w; pu += now_ * wu; pv += now_ * wv;
    }
  }
  let before = frameOf(r + rv * over, ru, rv); let after = frameOf(p + pv * over, pu, pv);
  let turn = after.axes * transpose(before.axes);
  var at = after.at;
  // (the sheet between its nodes kept off the limbs as its nodes are, where it was not worn closer at rest)
  let i0 = i32(u); let i1 = select(min(i0 + 1, nu - 1), (i0 + 1) % nu, C.grid.z == 1); let j0 = i32(v) * nu; let j1 = j0 + nu;
  let fu = c.u - u; let fv = v0 - v; let all = i32(C.more.z);
  let out = after.axes[2] * sign(dot(before.axes[2], rest[i0 + j0].out.xyz) + 1e-6);
  for (var q = 0; q < i32(C.more.z); q++) {
    let l = C.capsules[q]; let a = l.a1.xyz; let ab = l.b1.xyz - a;
    let t = clamp(dot(at - a, ab) / max(dot(ab, ab), 1e-9), 0.0, 1.0);
    let off = at - a - ab * t; let gap = length(off);
    let over_ = mix(mix(clear[(i0 + j0) * all + q], clear[(i1 + j0) * all + q], fu), mix(clear[(i0 + j1) * all + q], clear[(i1 + j1) * all + q], fu), fv);
    let least = mix(l.a1.w, l.b1.w, t) + over_ - 0.002;
    if (gap < least) {
      var way = off / max(gap, 1e-6);
      // (a strand out by the shortest way: `simulate`)
      if (select(dot(way, out) < 0.0, gap < 1e-4, C.grid.z == 2)) { way = out; }
      at += way * min(least - gap, 0.05);
    }
  }
  posed[k] = Posed(at + turn * (c.at - before.at) + C.eye.xyz, packTurn(turnOf(turn)));
}
