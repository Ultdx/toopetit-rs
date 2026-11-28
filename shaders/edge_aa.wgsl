@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@group(0) @binding(0) var color: texture_2d<f32>;
@group(0) @binding(1) var aux: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
fn lum(c: vec3f) -> f32 { let k = max(c, vec3f(0.0)); return dot(sqrt(k / (1.0 + k)), vec3f(0.2126, 0.7152, 0.0722)); }
fn C(q: vec2i) -> vec4f { let s = vec2i(textureDimensions(color)); return textureLoad(color, clamp(q, vec2i(0), s - 1), 0); }
fn L(q: vec2i) -> f32 { return lum(C(q).rgb); }
fn E(q: vec2i) -> vec4f { let s = vec2i(textureDimensions(aux)); if (any(q < vec2i(0)) || any(q >= s)) { return vec4f(0.0); } return textureLoad(aux, q, 0); }
@fragment fn edges(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let q = vec2i(pos.xy);
  let l = L(q); let left = L(q + vec2i(-1, 0)); let top = L(q + vec2i(0, -1));
  let d = abs(vec2f(l - left, l - top));
  var e = step(vec2f(0.1), d);
  if (e.x + e.y == 0.0) { return vec4f(0.0); }
  var m = max(d, abs(vec2f(l - L(q + vec2i(1, 0)), l - L(q + vec2i(0, 1)))));
  m = max(m, abs(vec2f(left - L(q + vec2i(-2, 0)), top - L(q + vec2i(0, -2)))));
  e *= step(vec2f(max(m.x, m.y)), 2.0 * d);
  return vec4f(e, 0.0, 1.0);
}
fn seg(p1: vec2f, p2: vec2f, x: f32) -> vec2f {
  let d = p2 - p1; let x1 = x; let x2 = x + 1.0;
  let y1 = p1.y + d.y * (x1 - p1.x) / d.x; let y2 = p1.y + d.y * (x2 - p1.x) / d.x;
  if (!((x1 >= p1.x && x1 < p2.x) || (x2 > p1.x && x2 <= p2.x))) { return vec2f(0.0); }
  if ((y1 >= 0.0) == (y2 >= 0.0) || abs(y1) < 1e-4 || abs(y2) < 1e-4) { let a = (y1 + y2) / 2.0; return select(vec2f(0.0, abs(a)), vec2f(abs(a), 0.0), a < 0.0); }
  let xc = -p1.y * d.x / d.y + p1.x; let f = fract(xc);
  let a1 = select(0.0, y1 * f / 2.0, xc > p1.x); let a2 = select(0.0, y2 * (1.0 - f) / 2.0, xc < p2.x);
  let a = select(-a2, a1, abs(a1) > abs(a2));
  return select(vec2f(abs(a2), abs(a1)), vec2f(abs(a1), abs(a2)), a < 0.0);
}
fn smoothArea(d: f32, a1: vec2f, a2: vec2f) -> vec2f {
  let p = clamp(d / 32.0, 0.0, 1.0);
  return mix(sqrt(a1 * 2.0) * 0.5, a1, p) + mix(sqrt(a2 * 2.0) * 0.5, a2, p);
}
fn areaOrtho(pattern: i32, left: f32, right: f32) -> vec2f {
  let d = left + right + 1.0; let h = d / 2.0;
  switch pattern {
    case 1: { return select(vec2f(0.0), seg(vec2f(0.0, -0.5), vec2f(h, 0.0), left), left <= right); }
    case 2: { return select(vec2f(0.0), seg(vec2f(h, 0.0), vec2f(d, -0.5), left), left >= right); }
    case 3: { return smoothArea(d, seg(vec2f(0.0, -0.5), vec2f(h, 0.0), left), seg(vec2f(h, 0.0), vec2f(d, -0.5), left)); }
    case 4: { return select(vec2f(0.0), seg(vec2f(0.0, 0.5), vec2f(h, 0.0), left), left <= right); }
    case 6, 7, 14: { return seg(vec2f(0.0, 0.5), vec2f(d, -0.5), left); }
    case 8: { return select(vec2f(0.0), seg(vec2f(h, 0.0), vec2f(d, 0.5), left), left >= right); }
    case 9, 11, 13: { return seg(vec2f(0.0, -0.5), vec2f(d, 0.5), left); }
    case 12: { return smoothArea(d, seg(vec2f(0.0, 0.5), vec2f(h, 0.0), left), seg(vec2f(h, 0.0), vec2f(d, 0.5), left)); }
    default: { return vec2f(0.0); }
  }
}
fn ends(e1: f32, e2: f32) -> i32 {
  let a = i32(round(e1)); let b = i32(round(e2));
  return select(select(select(0, 4, a == 1), 1, a == 3), 5, a == 4) + select(select(select(0, 8, b == 1), 2, b == 3), 10, b == 4);
}
@fragment fn weights(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let q = vec2i(pos.xy); let e = E(q); var w = vec4f(0.0);
  if (e.g > 0.5) {
    var a = q.x; var b = q.x;
    for (var i = 0; i < 32; i++) { if (E(vec2i(a, q.y)).r + E(vec2i(a, q.y - 1)).r > 0.0 || E(vec2i(a - 1, q.y)).g < 0.5) { break; } a -= 1; }
    for (var i = 0; i < 32; i++) { if (E(vec2i(b + 1, q.y)).r + E(vec2i(b + 1, q.y - 1)).r > 0.0 || E(vec2i(b + 1, q.y)).g < 0.5) { break; } b += 1; }
    let p = ends(3.0 * E(vec2i(a, q.y)).r + E(vec2i(a, q.y - 1)).r, 3.0 * E(vec2i(b + 1, q.y)).r + E(vec2i(b + 1, q.y - 1)).r);
    let r = areaOrtho(p, f32(q.x - a), f32(b - q.x)); w = vec4f(r, w.zw);
  }
  if (e.r > 0.5) {
    var a = q.y; var b = q.y;
    for (var i = 0; i < 32; i++) { if (E(vec2i(q.x, a)).g + E(vec2i(q.x - 1, a)).g > 0.0 || E(vec2i(q.x, a - 1)).r < 0.5) { break; } a -= 1; }
    for (var i = 0; i < 32; i++) { if (E(vec2i(q.x, b + 1)).g + E(vec2i(q.x - 1, b + 1)).g > 0.0 || E(vec2i(q.x, b + 1)).r < 0.5) { break; } b += 1; }
    let p = ends(3.0 * E(vec2i(q.x, a)).g + E(vec2i(q.x - 1, a)).g, 3.0 * E(vec2i(q.x, b + 1)).g + E(vec2i(q.x - 1, b + 1)).g);
    let r = areaOrtho(p, f32(q.y - a), f32(b - q.y)); w = vec4f(w.xy, r);
  }
  return w;
}
@fragment fn blend(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let q = vec2i(pos.xy); let c = C(q); let own = E(q);
  let a = vec4f(E(q + vec2i(1, 0)).a, E(q + vec2i(0, 1)).g, own.b, own.r);
  if (dot(a, vec4f(1.0)) < 1e-5) { return c; }
  var o = c.rgb;
  if (max(a.x, a.z) > max(a.y, a.w)) {
    let k = vec2f(a.x, a.z) / (a.x + a.z);
    o = k.x * mix(c.rgb, C(q + vec2i(1, 0)).rgb, a.x) + k.y * mix(c.rgb, C(q - vec2i(1, 0)).rgb, a.z);
  } else {
    let k = vec2f(a.y, a.w) / (a.y + a.w);
    o = k.x * mix(c.rgb, C(q + vec2i(0, 1)).rgb, a.y) + k.y * mix(c.rgb, C(q - vec2i(0, 1)).rgb, a.w);
  }
  return vec4f(o, c.a);
}
fn lumAt(uv: vec2f) -> f32 { return lum(textureSampleLevel(color, lin, uv, 0.0).rgb); }
@fragment fn fxaa(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let q = vec2i(pos.xy); let c = C(q); let s = vec2f(textureDimensions(color));
  let lM = lum(c.rgb); let lN = L(q + vec2i(0, -1)); let lS = L(q + vec2i(0, 1)); let lW = L(q + vec2i(-1, 0)); let lE = L(q + vec2i(1, 0));
  let lo = min(lM, min(min(lN, lS), min(lW, lE))); let hi = max(lM, max(max(lN, lS), max(lW, lE))); let range = hi - lo;
  if (range < max(0.0312, hi * 0.125)) { return c; }
  let lNW = L(q + vec2i(-1, -1)); let lNE = L(q + vec2i(1, -1)); let lSW = L(q + vec2i(-1, 1)); let lSE = L(q + vec2i(1, 1));
  let horz = abs(lNW + lNE - 2.0 * lN) + 2.0 * abs(lW + lE - 2.0 * lM) + abs(lSW + lSE - 2.0 * lS) >= abs(lNW + lSW - 2.0 * lW) + 2.0 * abs(lN + lS - 2.0 * lM) + abs(lNE + lSE - 2.0 * lE);
  let l1 = select(lW, lN, horz); let l2 = select(lE, lS, horz);
  let g1 = abs(l1 - lM); let g2 = abs(l2 - lM); let neg = g1 >= g2;
  let grad = 0.25 * max(g1, g2); let edge = 0.5 * (select(l2, l1, neg) + lM);
  let sgn = select(1.0, -1.0, neg);
  let across = select(vec2f(sgn / s.x, 0.0), vec2f(0.0, sgn / s.y), horz);
  let along = select(vec2f(0.0, 1.0 / s.y), vec2f(1.0 / s.x, 0.0), horz);
  let uv0 = pos.xy / s; let uv = uv0 + across * 0.5;
  var u1 = uv - along; var u2 = uv + along;
  var e1 = lumAt(u1) - edge; var e2 = lumAt(u2) - edge;
  var r1 = abs(e1) >= grad; var r2 = abs(e2) >= grad;
  for (var i = 1; i < 12; i++) {
    if (r1 && r2) { break; }
    let k = select(select(select(1.0, 1.5, i == 5), 2.0, i >= 6), select(4.0, 8.0, i >= 11), i >= 10);
    if (!r1) { u1 -= along * k; e1 = lumAt(u1) - edge; r1 = abs(e1) >= grad; }
    if (!r2) { u2 += along * k; e2 = lumAt(u2) - edge; r2 = abs(e2) >= grad; }
  }
  let t1 = select(uv0.y - u1.y, uv0.x - u1.x, horz); let t2 = select(u2.y - uv0.y, u2.x - uv0.x, horz);
  let near1 = t1 < t2;
  let off = select(0.0, 0.5 - min(t1, t2) / (t1 + t2), (select(e2, e1, near1) < 0.0) != (lM < edge));
  let sub = clamp(abs((2.0 * (lN + lS + lW + lE) + lNW + lNE + lSW + lSE) / 12.0 - lM) / range, 0.0, 1.0);
  let sub2 = (-2.0 * sub + 3.0) * sub * sub;
  return vec4f(textureSampleLevel(color, lin, uv0 + across * max(off, sub2 * sub2 * 0.75), 0.0).rgb, c.a);
}
