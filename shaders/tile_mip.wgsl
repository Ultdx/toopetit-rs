@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> M: vec4u;
fn srgbEncode(c: vec3f) -> vec3f { let x = clamp(c, vec3f(0.0), vec3f(1.0)); return select(1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055, 12.92 * x, x <= vec3f(0.0031308)); }
fn srgbDecode(c: vec3f) -> vec3f { return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)); }
fn texel(p: vec2i, l: i32) -> vec4f { let c = textureLoad(src, p, l, 0); return select(c, vec4f(srgbDecode(c.rgb), c.a), M.x == 1u); }
@compute @workgroup_size(8, 8, 1) fn mip(@builtin(global_invocation_id) g: vec3u) {
  let size = textureDimensions(dst);
  if (g.x >= size.x || g.y >= size.y) { return; }
  let l = i32(g.z); let p = vec2i(g.xy) * 2;
  let c = (texel(p, l) + texel(p + vec2i(1, 0), l) + texel(p + vec2i(0, 1), l) + texel(p + vec2i(1, 1), l)) * 0.25;
  textureStore(dst, g.xy, l, select(c, vec4f(srgbEncode(c.rgb), c.a), M.x == 1u));
}