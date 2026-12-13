struct Params {
  eye: vec4f, forward: vec4f, right: vec4f, up: vec4f, sky: vec4f, fogColor: vec4f, cursor: vec4f,
  resolution: vec2f, fov: f32, time: f32, fogDensity: f32, farDistance: f32, depthNear: f32, depthFar: f32,
  daylight: f32, treeSize: i32, selected: i32, view: i32, bulletCount: i32, smoothOn: i32, subblockOn: i32, lightCount: i32,
  highlightOn: i32, beamDetail: f32, fogStart: f32, fogEnd: f32,
  lightPos: array<vec4f, 16>, lightColor: array<vec4f, 16>,
  bulletA: array<vec4f, 16>, bulletB: array<vec4f, 16>,
  treeCorner: vec4f, treeGrid: vec4i, treeWrap: vec4i, treeDetail: f32, treeSmooth: i32, treeFrame: i32, treeFlags: i32, treeEye: vec4i, treeEyeFrac: vec4f,
  sunDir: vec4f, sunColor: vec4f, skyLight: vec4f, lighting: vec4f, jitter: vec4f, horizon: vec4f, sun: vec4f, extra: vec4f,
  prevEye: vec4f, prevForward: vec4f, prevRight: vec4f, prevUp: vec4f,
  movers: array<vec4f, 8>, moverInfo: vec4f, bake: vec4f, image: vec4f, skyGridLo: vec4f, skyGridInfo: vec4f, skyGridWrap: vec4f, sunMapO: vec4f, sunMapU: vec4f, sunMapV: vec4f, sunMapL: vec4f, coarseLo: vec4f, coarseInfo: vec4f, coarseWrap: vec4f, sunFarO: vec4f, sunFarU: vec4f, sunFarV: vec4f, sunFarL: vec4f,
  looksOn: vec4f, atmosphere: vec4f, scattering: vec4f, extras: vec4f, grids: vec4f, sunBoxU: vec4f, sunBoxV: vec4f, sunBoxes: array<vec4f, 8>,
  clouds: vec4f, cloudDrift: vec4f, wind: vec4f, windPhase: vec4f, seaWind: vec4f, cloudGridAt: vec4f, cloudShape: vec4f, cloudTower: vec4f, cirrus: vec4f, front: vec4f, frontAt: vec4f, frontTo: vec4f, flash: vec4f, flashColor: vec4f, wet: vec4f, precipSky: vec4f, snowCover: vec4f, rainbow: vec4f, frontShape: vec4f, frontExtra: vec4f, frontRain: vec4f, frontCell: vec4f, frontTint: vec4f, towers: vec4f, cloudGrid: array<vec4f, 1024>,
  entries: array<vec4f, 256>, looks: array<vec4f, 1024>,
};
// The palette (phase 20): an entry's look and matter, a look's colour.
fn entryLook(m: i32) -> i32 { return i32(P.entries[m].x); }
fn entryMatter(m: i32) -> i32 { return i32(P.entries[m].z); }
fn lookColor(l: i32) -> vec3f { return P.looks[4 * l].xyz; }
// The fog's colour seen along rd (phase 26.2): with the scene's scattering, lit toward the light (sun or moon) by the phase of
// Henyey-Greenstein (scattering.x its share, scattering.y its anisotropy), so lighter and tinted toward a low sun.
fn fogLight(rd: vec3f) -> vec3f {
  if (P.scattering.x <= 0.0) { return P.fogColor.xyz; }
  let g = P.scattering.y;
  return P.fogColor.xyz + P.sunColor.xyz * P.scattering.x * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * dot(rd, P.sunDir.xyz), 1.5);
}
// Atmosphere (phase 26.2), for every pass that draws the scene (rays, water, lava, grains): c seen at t m along rd from the eye
// (t < 0: the sky, no distance fog) through the fog of the view distance (linear from fogStart to fogEnd) or the indoor one
// (exponential), and the scene's height fog: density atmosphere.z at atmosphere.x m, falling by exp(-atmosphere.y) per metre up,
// its integral along the ray exact (to the end of the sky for t < 0). A scene without them: the fog of before.
fn atmosphere(c: vec3f, rd: vec3f, t: f32) -> vec3f {
  var amount = 0.0;
  if (t >= 0.0) { amount = select(1.0 - exp(-t * P.fogDensity), smoothstep(P.fogStart, P.fogEnd, t), P.fogEnd > 0.0); }
  let b = P.atmosphere.y;
  if (b > 0.0) {
    // (the density at the eye minus at the end, over b rd.y; the exponents bounded: a ray far down into the fog is all fog)
    let s = select(t, 1e5, t < 0.0);
    let e0 = exp(clamp(-b * (P.eye.y - P.atmosphere.x), -80.0, 80.0));
    let e1 = exp(clamp(-b * (P.eye.y + rd.y * s - P.atmosphere.x), -80.0, 80.0));
    let along = select((e0 - e1) / (b * rd.y), e0 * s, abs(b * rd.y * s) < 1e-4);
    // (the sky: only toward its horizon, as skyColor mixes in the fog's colour; higher up its colour is already the atmosphere's,
    // and the whole sky turned pale through a fog 50 m thick)
    let haze = (1.0 - exp(-P.atmosphere.z * along)) * select(1.0, 1.0 - smoothstep(-0.02, 0.4, rd.y), t < 0.0);
    amount = 1.0 - (1.0 - amount) * (1.0 - haze);
  }
  return mix(c, fogLight(rd), amount);
}
// The clouds' edge in their field for a cover of 0 to 1 (its values gather around 0.5), and the share of the front at a point (phase 32).
fn cloudEdge(cover: f32) -> f32 { return mix(0.7, 0.24, cover); }
// (how far behind the line of the front p is, m, its bend included; weather.ts: frontShare. P.frontShape: its length's middle, half its length (0: without
// end), the fade at its ends, its bend; frontExtra.x the bend's wave number)
fn frontLine(p: vec2f) -> f32 {
  let across = dot(vec2f(-P.front.y, P.front.x), p);
  let a = across * P.frontExtra.x;
  return P.front.z - dot(P.front.xy, p) + P.frontShape.w * (sin(a) + 0.5 * sin(a * 2.3 + 1.7)) / 1.5;
}
// Where the ground holds water once it has rained long enough (0 to 1): a low noise of the place, the same for the ground and for the grass, which does not grow in it.
fn puddleAt(p: vec2f) -> f32 {
  let q = p * P.snowCover.z; // (the noise's period is about 10 m)
  let low = 0.5 + 0.5 * sin(q.x * 0.61 + sin(q.y * 0.43) * 2.1) * sin(q.y * 0.53 + sin(q.x * 0.37) * 2.3) + 0.12 * sin(q.x * 2.7 + q.y * 1.9);
  let c = P.snowCover.w; // (how much of the flat ground: 1, about a tenth)
  return smoothstep(1.0 - 0.24 * c, 1.08 - 0.24 * c, low) * smoothstep(0.45, 0.9, P.wet.x) * min(c * 8.0, 1.0);
}
// What a lightning flash adds to a water's mirror at p along the reflected ray rv (P.frontExtra.w its gain, options.lightningWater): a wide glitter under it,
// wherever it stands, seen in the image or not; weaker with the distance, as it lights the clouds.
fn flashMirror(p: vec3f, rv: vec3f) -> vec3f {
  if (P.flash.w <= 0.0 || P.clouds.w <= 0.0 || P.frontExtra.w <= 0.0) { return vec3f(0.0); }
  let v = P.flash.xyz - p; let L = length(v);
  return P.flashColor.xyz * (P.flash.w * P.frontExtra.w * exp(-L / P.flashColor.w) * pow(max(dot(rv, v / L), 0.0), 24.0));
}
// A front's storm cells at p: 1 in a core, 0 between two (P.frontCell.x their spacing; the same in JS, frontCell).
fn frontCellAt(p: vec2f) -> f32 {
  if (P.frontCell.x <= 0.0) { return 1.0; }
  let a = dot(vec2f(-P.front.y, P.front.x), p) * 6.2831853 / P.frontCell.x; let b = frontLine(p) * 6.2831853 / P.frontCell.x;
  return smoothstep(-0.3, 0.5, 0.6 * sin(a + 1.4 * sin(a * 0.37 + 1.1) + b * 0.3) + 0.4 * sin(a * 1.9 + 2.2 - b * 0.45));
}
fn cloudFront(p: vec2f) -> f32 {
  if (P.front.w <= 0.0) { return 0.0; }
  let d = frontLine(p);
  var w = smoothstep(-P.frontAt.x, 0.0, d) * (1.0 - smoothstep(P.frontAt.y, P.frontAt.y + P.frontAt.z, d)) * P.front.w;
  if (P.frontShape.y > 0.0) { w *= 1.0 - smoothstep(P.frontShape.y - P.frontShape.z, P.frontShape.y, abs(dot(vec2f(-P.front.y, P.front.x), p) - P.frontShape.x)); }
  return w;
}
struct Post { info: vec4f, look: vec4f, more: vec4f, waves: vec4f, ring: array<vec4f, 8>, haze: array<vec4f, 8>, shell: array<vec4f, 8>, pix: vec4f, crop: vec4f, palLab: array<vec4f, 32>, palRgb: array<vec4f, 32> };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var image: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var<uniform> V: Post;
@group(0) @binding(4) var<storage, read> exposure: array<f32, 4>;
@group(0) @binding(5) var bloom: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
fn shoulder(x: vec3f) -> vec3f { return select(x, 0.8 + 0.2 * (1.0 - exp(-(x - 0.8) / 0.2)), x > vec3f(0.8)); }
fn neutral(c0: vec3f) -> vec3f {
  let x = min(c0.r, min(c0.g, c0.b));
  var c = c0 - select(0.04, x - 6.25 * x * x, x < 0.08) * V.look.w;
  let peak = max(c.r, max(c.g, c.b));
  if (peak < 0.76) { return c; }
  let n = 1.0 - 0.0576 / (peak - 0.52);
  c *= n / peak;
  return mix(c, vec3f(n), 1.0 - 1.0 / (0.15 * (peak - n) + 1.0));
}
fn agx(c0: vec3f) -> vec3f {
  let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let x = (clamp(log2(max(m * c0, vec3f(1e-10))), vec3f(-12.47393), vec3f(4.026069)) + 12.47393) / 16.499999;
  let x2 = x * x; let x4 = x2 * x2;
  let y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  let inv = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  return pow(max(inv * y, vec3f(0.0)), vec3f(2.2));
}
// The scene's own contrast and colours (`environment.tone`; V.more.z, w: 1 and 1 without): its luminance spread about a middle grey of 0.18, each
// colour's own hue kept, then its colours taken from grey or pushed away from it.
fn graded(c: vec3f) -> vec3f {
  let y = dot(c, vec3f(0.2126, 0.7152, 0.0722));
  return max(mix(vec3f(y), c, V.more.w), vec3f(0.0)) * pow(max(y, 1e-5) / 0.18, V.more.z - 1.0);
}
fn srgb(c0: vec3f) -> vec3f { let c = clamp(c0, vec3f(0.0), vec3f(1.0)); return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3f(0.0031308)); }
fn bayer(p: vec2u, bits: u32) -> f32 {
  var v = 0u;
  for (var i = 0u; i < bits; i++) {
    let a = (p.x >> i) & 1u; let b = (p.y >> i) & 1u;
    v = v | ((((a ^ b) << 1u) | b) << (2u * (bits - 1u - i)));
  }
  return (f32(v) + 0.5) / f32(1u << (2u * bits));
}
fn oklab(c: vec3f) -> vec3f {
  let l = select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
  let m = pow(max(vec3f(dot(vec3f(0.4122214708, 0.5363325363, 0.0514459929), l), dot(vec3f(0.2119034982, 0.6806995451, 0.1073969566), l), dot(vec3f(0.0883024619, 0.2817188376, 0.6299787005), l)), vec3f(1e-9)), vec3f(1.0 / 3.0));
  return vec3f(dot(vec3f(0.2104542553, 0.793617785, -0.0040720468), m), dot(vec3f(1.9779984951, -2.428592205, 0.4505937099), m), dot(vec3f(0.0259040371, 0.7827717662, -0.808675766), m));
}
fn quantize(c0: vec3f, cell: vec2f) -> vec3f {
  let c = clamp(c0, vec3f(0.0), vec3f(1.0));
  let th = bayer(vec2u(cell), u32(V.pix.z));
  let n = i32(V.pix.w);
  if (n >= 2) {
    let lab = oklab(c);
    var i1 = 0; var i2 = 0; var d1 = 1e9; var d2 = 1e9;
    for (var i = 0; i < 32; i++) {
      if (i >= n) { break; }
      let e = lab - V.palLab[i].xyz; let d = dot(e, e);
      if (d < d1) { d2 = d1; i2 = i1; d1 = d; i1 = i; } else if (d < d2) { d2 = d; i2 = i; }
    }
    let s1 = sqrt(d1); let s2 = sqrt(d2);
    return V.palRgb[select(i1, i2, th < s1 / max(s1 + s2, 1e-6) * V.pix.y)].xyz;
  }
  let L = V.crop.z;
  if (L >= 2.0) { return floor(c * (L - 1.0) + 0.5 + (th - 0.5) * V.pix.y) / (L - 1.0); }
  return c;
}
// The hot air behind a front: a shimmer of the image (in image heights, x times the aspect).
fn shimmer(uv0: vec2f, a: f32, h: vec4f, i: i32, f: f32) -> vec2f {
  let q = vec2f(uv0.x * a, uv0.y) * 55.0;
  return vec2f(sin(q.y + 0.6 * q.x + h.x * 23.0 + f32(i) * 1.7) + 0.5 * sin(2.3 * q.x - 1.7 * q.y - h.x * 31.0), cos(q.x - 0.4 * q.y - h.x * 19.0) + 0.5 * cos(2.1 * q.y + 1.3 * q.x + h.x * 29.0)) * (f * 0.67);
}
// A blast's shock wave as a shell of air (session 87, V.waves.y 2): the pixel's ray against each sphere, the front a gaussian shell of
// thickness s.x around its radius, integrated over the two stretches where the ray crosses it, cut at the scene's distance D (what is in
// front hides it: a wall). The image is read off by the ray's bend, the gradient of the shell across the ray (its column density's
// derivative: strongest at the limb, toward the centre outside the front, away from it inside), times how far behind it what is seen
// lies (V.waves.z, V.waves.w); the front lit by its column density; the hot air by the ray's chord through its sphere. 3.12 √(R w):
// a thin shell's column density at its limb; 2.3 √(R w): its largest derivative times its thickness (numbers for w ≪ R, measured).
fn shell(uv0: vec2f, a: f32, D: f32) -> vec3f {
  let p = vec2f((uv0.x * 2.0 - 1.0) * a, 1.0 - 2.0 * uv0.y);
  let rd = normalize(P.forward.xyz + P.fov * (p.x * P.right.xyz + p.y * P.up.xyz));
  var bend = vec3f(0.0); var off = vec2f(0.0); var light = 0.0;
  for (var i = 0; i < i32(V.waves.x); i++) {
    let c = V.ring[i].xyz; let R = V.ring[i].w; let s = V.shell[i]; let h = V.haze[i];
    let w = s.x;
    let b = dot(c, rd);
    let rho2 = max(dot(c, c) - b * b, 0.0);
    let outer = R + 3.0 * w;
    if (rho2 < outer * outer && R > 0.0) {
      let A = sqrt(outer * outer - rho2);
      let inner = max(R - 3.0 * w, 0.0);
      let B = sqrt(max(inner * inner - rho2, 0.0));
      var sumB = vec3f(0.0); var sumL = 0.0;
      for (var side = 0; side < 2; side++) {
        let t0 = select(b + B, b - A, side == 0); let t1 = select(b + A, b - B, side == 0);
        let lo = max(t0, 0.0); let hi = min(t1, D);
        if (hi <= lo) { continue; }
        // (a whole crossing well inside the limb, nothing cutting it: in closed form, its bend √π w² ρ R / q³ outward and its light
        // √π w R / q, q = √(R² − ρ²); within 5 % and 0.2 % of the integral once B > w)
        if (B > w && lo == t0 && hi == t1 && t0 > 1.0) {
          let qR = sqrt(max(R * R - rho2, 1e-6)); let rho = sqrt(rho2);
          let tc = select(b + qR, b - qR, side == 0);
          sumB += (rd * b - c) * (1.7725 * w * w * R / (qR * qR * qR) * min(1.0, V.waves.w + (D - tc) / V.waves.z));
          sumL += 1.7725 * w * R / qR;
          continue;
        }
        let dt = (hi - lo) / 6.0;
        for (var k = 0; k < 6; k++) {
          let t = lo + (f32(k) + 0.5) * dt;
          let q = rd * t - c;
          let r = max(length(q), 1e-4);
          let x = (r - R) / w;
          let g = exp(-x * x) * dt * smoothstep(0.0, 1.0, t);
          let nrm = q / r;
          sumB += (nrm - rd * dot(nrm, rd)) * (-2.0 * x * g * min(1.0, V.waves.w + (D - t) / V.waves.z));
          sumL += g;
        }
      }
      let rw = sqrt(R * w) + 1e-4;
      bend += sumB * (s.y / (2.3 * rw));
      light += sumL * s.z / (3.12 * rw);
    }
    // (its hot air: the share of its sphere's diameter the ray crosses in front of the scene)
    let hot2 = h.y * h.y;
    if (rho2 < hot2) {
      let half = sqrt(hot2 - rho2);
      let lo = max(b - half, 0.0); let hi = min(b + half, D);
      if (hi > lo) { off += shimmer(uv0, a, h, i, (hi - lo) / (2.0 * h.y) * min(1.0, V.waves.w + (D - 0.5 * (lo + hi)) / V.waves.z) * h.z); }
    }
  }
  off += vec2f(dot(bend, P.right.xyz), -dot(bend, P.up.xyz));
  return vec3f(off.x / a, off.y, light);
}
// A blast's shock wave (phase 33.6; session 86): where the image is read across each ring, pushed out ahead of its front and pulled in
// behind it, the air behind it shimmering, and how much its front lights (xy: the offset, z: the light). Before (V.waves.y 0): its front
// alone, a fifth as strong. Session 87 (V.waves.y 2): a shell in the scene (shell); these rings of the image ('ondeplate') were drawn over
// everything, a wall in front of the blast included.
fn shock(uv0: vec2f, D: f32) -> vec3f {
  let n = i32(V.waves.x);
  if (n == 0) { return vec3f(0.0); }
  let a = V.info.x / V.info.y;
  if (V.waves.y > 1.5) { return shell(uv0, a, D); }
  var off = vec2f(0.0);
  var light = 0.0;
  for (var i = 0; i < n; i++) {
    let r = V.ring[i];
    let h = V.haze[i];
    let d = vec2f((uv0.x - r.x) * a, uv0.y - r.y);
    let l = max(length(d), 1e-4);
    if (V.waves.y < 0.5) {
      let k0 = (l - r.z) / (0.015 + 0.3 * r.z);
      off -= d / l * (exp(-k0 * k0) * k0 * r.w);
      continue;
    }
    let k = (l - r.z) / (0.006 + 0.12 * r.z);
    let g = exp(-k * k);
    off -= d / l * (k * g * 2.33 * r.w);
    light += g * r.w;
    if (l < h.y) { off += shimmer(uv0, a, h, i, (1.0 - l / h.y) * h.z); }
  }
  return vec3f(off.x / a, off.y, light);
}
@fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
  // (pixel art: the block of the pixel, its traced pixel; the middle of its block on the screen)
  let cell = floor((at.xy + V.crop.xy) / V.pix.x);
  let position = vec4f((cell + 0.5) * V.pix.x - V.crop.xy, at.zw);
  let size = vec2f(textureDimensions(image));
  // (the scene's distance at this pixel, the image's alpha: what hides a wave; the sky, or none, far)
  let seen = select(1e6, textureLoad(image, vec2i(min(position.xy / V.info.xy * size, size - 1.0)), 0).a, V.waves.x > 0.5);
  let wave = shock(position.xy / V.info.xy, select(seen, 1e6, seen <= 0.0)); let uv = position.xy / V.info.xy + wave.xy;
  if (P.view >= 3) { return vec4f(textureLoad(image, vec2i(min(uv * size, size - 1.0)), 0).rgb, 1.0); }
  let e = 1.0 / size;
  var c = textureLoad(image, vec2i(clamp(cell + round(wave.xy * V.info.xy / V.pix.x), vec2f(0.0), size - 1.0)), 0);
  // (along a front: red and blue read a little apart, the air lit by it)
  if (wave.z > 1e-4) {
    c = vec4f(textureSampleLevel(image, lin, uv + wave.xy * 0.2, 0.0).r, c.g, textureSampleLevel(image, lin, uv - wave.xy * 0.2, 0.0).b, c.a);
    c = vec4f(c.rgb * (1.0 + 2.5 * wave.z), c.a);
  }
  // (pixel art: neither sharpened nor blurred far away)
  var col = c.rgb;
  // (look: tone mapping 0 shoulder, 1 neutral, 2 AgX; the bloom's share; 1 / its levels; the share of Neutral's toe)
  if (V.look.y > 0.0) { col = mix(col, textureSampleLevel(bloom, lin, uv, 0.0).rgb * V.look.z, V.look.y); }
  // (more.y: the scene's own exposure, over the eye's)
  var x = col * exposure[0] * V.more.y;
  if (V.more.z != 1.0 || V.more.w != 1.0) { x = graded(x); }
  var o: vec3f;
  if (V.look.x > 1.5) { o = srgb(agx(x)); } else if (V.look.x > 0.5) { o = srgb(neutral(x)); } else { o = pow(shoulder(x), vec3f(0.4545)); }
  let v = uv - 0.5;
  return vec4f(quantize(o * (1.0 - 0.18 * dot(v, v)), cell), 1.0);
}
