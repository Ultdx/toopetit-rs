// Diagnostic view. Read the actual first opaque voxel hit before fog, temporal
// filtering, translucent water or screen overlays. No world-space estimates.
@group(0) @binding(0) var hitA: texture_2d<f32>;
@group(0) @binding(1) var hitB: texture_2d<i32>;
struct Mask {
  size: vec4u,
  bits: array<vec4u, 2>,
}
@group(0) @binding(2) var<uniform> tags: Mask;

@vertex fn vs(@builtin(vertex_index) n: u32) -> @builtin(position) vec4f {
  let xy = vec2f(f32((n << 1u) & 2u), f32(n & 2u));
  return vec4f(2.0 * xy - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let p = vec2i(position.xy * vec2f(textureDimensions(hitA)) / vec2f(tags.size.xy));
  let b = vec4u(textureLoad(hitB, p, 0));
  let who = (b.x >> 22u) | ((b.y >> 22u) << 10u);
  if (who != 2048u) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let m = b.z >> 24u;
  let level = (b.w >> 24u) & 15u;
  let selected = tags.bits[m >> 7u][(m >> 5u) & 3u] & (1u << (m & 31u));
  if (level < 8u || selected == 0u) { return vec4f(0.18, 0.18, 0.18, 1.0); }
  let t = textureLoad(hitA, p, 0).w;
  if (t < 2000.0) { return vec4f(0.0, 0.0, 1.0, 1.0); }
  if (t < 5000.0) { return vec4f(0.0, 1.0, 1.0, 1.0); }
  if (t < 10000.0) { return vec4f(0.0, 1.0, 0.0, 1.0); }
  if (t < 15000.0) { return vec4f(1.0, 1.0, 0.0, 1.0); }
  if (t < 18000.0) { return vec4f(1.0, 0.0, 0.0, 1.0); }
  if (t < 20000.0) { return vec4f(1.0, 0.0, 1.0, 1.0); }
  return vec4f(1.0);
}
