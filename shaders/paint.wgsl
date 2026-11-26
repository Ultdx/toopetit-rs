
struct Paint { a: vec4f, b: vec4f, c: vec4f };
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var<uniform> U: Paint;
@group(0) @binding(3) var tensor: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
// (colours compressed for the statistics: the image is linear HDR)
fn squash(c: vec3f) -> vec3f { return c / (1.0 + max(c, vec3f(0.0))); }
fn ihash(p: vec2u) -> f32 { var h = p.x * 1664525u + p.y * 1013904223u; h = h ^ (h >> 16u); h = h * 2246822519u; h = h ^ (h >> 13u); return f32(h & 65535u) / 65535.0; }
fn vnoise(q: vec2f) -> f32 {
  let i = vec2i(floor(q)); let f = fract(q); let u = f * f * (3.0 - 2.0 * f);
  let a = ihash(vec2u(i)); let b = ihash(vec2u(i + vec2i(1, 0))); let c = ihash(vec2u(i + vec2i(0, 1))); let d = ihash(vec2u(i + vec2i(1, 1)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
// The structure tensor of the image, a painted pixel's (E, F, G), from a Sobel a pixel and a half wide (smoother structure).
@fragment fn structure(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let uv = p.xy * U.b.zw; let d = U.b.zw * 1.5;
  let a = squash(textureSampleLevel(src, lin, uv + vec2f(-d.x, -d.y), 0.0).rgb); let b = squash(textureSampleLevel(src, lin, uv + vec2f(0.0, -d.y), 0.0).rgb);
  let c = squash(textureSampleLevel(src, lin, uv + vec2f(d.x, -d.y), 0.0).rgb); let e = squash(textureSampleLevel(src, lin, uv + vec2f(-d.x, 0.0), 0.0).rgb);
  let f = squash(textureSampleLevel(src, lin, uv + vec2f(d.x, 0.0), 0.0).rgb); let g = squash(textureSampleLevel(src, lin, uv + vec2f(-d.x, d.y), 0.0).rgb);
  let h = squash(textureSampleLevel(src, lin, uv + vec2f(0.0, d.y), 0.0).rgb); let k = squash(textureSampleLevel(src, lin, uv + vec2f(d.x, d.y), 0.0).rgb);
  let gx = (c + 2.0 * f + k - a - 2.0 * e - g) * 0.25;
  let gy = (g + 2.0 * h + k - a - 2.0 * b - c) * 0.25;
  return vec4f(dot(gx, gx), dot(gx, gy), dot(gy, gy), 1.0);
}
// The strokes: U.a the radius (painted pixels), the sharpness q, the canvas's grain, the saturation; U.b the share of the painting, the
// hardness, 1 / the painted size; U.c.x the brush's streaks, U.c.y the step between two reads of the ellipse (pixels).
@fragment fn strokes(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let px = U.b.zw; let uv = p.xy * px;
  let srcSize = vec2f(textureDimensions(src));
  let centre = textureLoad(src, vec2i(min(uv * srcSize, srcSize - 1.0)), 0);
  // (the structure, smoothed by four filtered reads around the pixel)
  var t = vec3f(0.0);
  for (var k = 0; k < 4; k++) { t += textureSampleLevel(tensor, lin, uv + (vec2f(f32(k & 1), f32(k >> 1)) - 0.5) * 1.5 * px, 0.0).xyz; }
  t *= 0.25;
  let root = sqrt(max((t.z - t.x) * (t.z - t.x) + 4.0 * t.y * t.y, 0.0));
  let l1 = 0.5 * (t.x + t.z + root); let l2 = 0.5 * (t.x + t.z - root);
  var dir = vec2f(l1 - t.x, -t.y);
  dir = select(vec2f(0.0, 1.0), normalize(dir), dot(dir, dir) > 1e-12);
  let phi = -atan2(dir.y, dir.x);
  let A = select(0.0, (l1 - l2) / (l1 + l2), l1 + l2 > 1e-8);
  let r = U.a.x;
  let ea = max(r * clamp(1.0 + A, 0.1, 2.0), 1.0); let eb = max(r * clamp(1.0 / (1.0 + A), 0.1, 2.0), 1.0);
  let cs = cos(phi); let sn = sin(phi);
  // (the ellipse walked in its own frame, a filtered read every U.c.y pixels along its axes: the bounding box of a turned ellipse, read
  // pixel by pixel, was up to 21 × 21 reads for some 80 inside it)
  let st = U.c.y; let mx = i32(ceil(ea / st)); let my = i32(ceil(eb / st));
  let zeta = 2.0 / r; let sinN = 0.38268343; let eta = (zeta + 0.92387953) / (sinN * sinN);
  var m: array<vec4f, 8>; var s: array<f32, 8>; var w: array<f32, 8>;
  for (var y = -my; y <= my; y++) {
    for (var x = -mx; x <= mx; x++) {
      let l = vec2f(f32(x), f32(y)) * st;
      let v = vec2f(l.x * 0.5 / ea, l.y * 0.5 / eb);
      if (dot(v, v) > 0.25) { continue; }
      let q = vec2f(cs * l.x + sn * l.y, cs * l.y - sn * l.x);
      let c = squash(textureSampleLevel(src, lin, uv + q * px, 0.0).rgb);
      let cc = dot(c, c);
      var sum = 0.0;
      var vxx = zeta - eta * v.x * v.x; var vyy = zeta - eta * v.y * v.y;
      var z = max(0.0, v.y + vxx); w[0] = z * z; sum += w[0];
      z = max(0.0, -v.x + vyy); w[2] = z * z; sum += w[2];
      z = max(0.0, -v.y + vxx); w[4] = z * z; sum += w[4];
      z = max(0.0, v.x + vyy); w[6] = z * z; sum += w[6];
      let u = 0.70710678 * vec2f(v.x - v.y, v.x + v.y);
      vxx = zeta - eta * u.x * u.x; vyy = zeta - eta * u.y * u.y;
      z = max(0.0, u.y + vxx); w[1] = z * z; sum += w[1];
      z = max(0.0, -u.x + vyy); w[3] = z * z; sum += w[3];
      z = max(0.0, -u.y + vxx); w[5] = z * z; sum += w[5];
      z = max(0.0, u.x + vyy); w[7] = z * z; sum += w[7];
      let g = exp(-3.125 * dot(v, v)) / max(sum, 1e-6);
      for (var k = 0; k < 8; k++) { let wk = w[k] * g; m[k] += vec4f(c * wk, wk); s[k] += cc * wk; }
    }
  }
  var out = vec3f(0.0); var total = 0.0;
  for (var k = 0; k < 8; k++) {
    if (m[k].w < 1e-5) { continue; }
    let mk = m[k].xyz / m[k].w;
    // (the sum of the three channels' variances: one sum of squares a sector)
    let vk = abs(s[k] / max(m[k].w, 1e-6) - dot(mk, mk));
    let wk = 1.0 / (1.0 + pow(U.b.y * 1000.0 * vk, 0.5 * U.a.y));
    out += mk * wk; total += wk;
  }
  let mean = select(squash(centre.rgb), clamp(out / max(total, 1e-6), vec3f(0.0), vec3f(0.999)), total > 0.0);
  var col = mean / (1.0 - mean);
  // (saturation, around the luminance; the canvas's weave and grain, on the painted pixels)
  let lum = dot(col, vec3f(0.2126, 0.7152, 0.0722));
  col = max(mix(vec3f(lum), col, U.a.w), vec3f(0.0));
  let cell = vec2u(p.xy);
  let weave = 0.5 * sin(p.x * 1.9) * sin(p.y * 1.9) + (ihash(cell) - 0.5);
  let along = vec2f(dot(p.xy, dir), dot(p.xy, vec2f(-dir.y, dir.x)));
  let streak = vnoise(along * vec2f(0.08, 0.6)) - 0.5;
  col *= 1.0 + U.a.z * weave + U.c.x * streak * (0.35 + 0.65 * A);
  return vec4f(mix(centre.rgb, col, U.b.x), centre.a);
}