// A character's bent surface as the sun sees it, in its tile of the skins' shadows (skins.rs): the rectangle of its silhouette along the sun's axes
// (P.sunBoxes), its height along the light from its middle for a depth, 0 the nearest the sun.
struct Posed { p: vec3f, q: u32 };
struct Face { corners: vec4u, cell: u32, look: u32 };
// u, v: the sun's axes (w: the rectangle's lowest along each, m from the eye); light: toward it (w: the body's radius); middle: its centre from the
// eye; size: the rectangle's, inverted.
struct Tile { u: vec4f, v: vec4f, light: vec4f, middle: vec4f, size: vec4f };
@group(0) @binding(0) var<uniform> T: Tile;
@group(1) @binding(0) var<storage, read> posed: array<Posed>;
@group(1) @binding(1) var<storage, read> faces: array<Face>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = posed[faces[i >> 2u].corners[i & 3u] & 0xffffffu].p;
  let at = (vec2f(dot(p, T.u.xyz), dot(p, T.v.xyz)) - vec2f(T.u.w, T.v.w)) * T.size.xy;
  return vec4f(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0, clamp(0.5 - 0.5 * dot(p - T.middle.xyz, T.light.xyz) / T.light.w, 0.0, 1.0), 1.0);
}
