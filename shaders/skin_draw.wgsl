// A character's bent surface drawn into the view's own images (view_tile_compute.wgsl): its normal and its distance, then its cell, its object and its
// matter, packed as the rays pack a hit. The lighting reads them as any object's: nothing of it knows a skin from a voxel.
// forward (w: the half height of the view at 1 m times its aspect), right (w: that half height), up, then the jitter over the image's size (xy) and the
// depth's near and far (zw).
struct View { forward: vec4f, right: vec4f, up: vec4f, more: vec4f };
struct Posed { p: vec3f, q: u32 };
// Its corners (the first one's high byte: the side it looks to), its cell (10 bits an axis), its matter, its part and its stored normal.
struct Face { corners: vec4u, cell: u32, look: u32 };
@group(0) @binding(0) var<uniform> V: View;
@group(1) @binding(0) var<storage, read> posed: array<Posed>;
@group(1) @binding(1) var<storage, read> faces: array<Face>;
// Per part: its corner in the model's box (cells) and its object's slot + 1 (0: not drawn). A cloth's: its side out of its wearer, then the one to it,
// its slot + 1 + 65536, and (x) how much nearer the eye than it is it is held to be before what it covers (1/10 mm).
@group(1) @binding(2) var<storage, read> parts: array<vec4i>;

fn rotateQ(v: vec3f, q: vec4f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
fn turnOf(u: u32) -> vec4f {
  let r = (vec3f(f32((u >> 20u) & 1023u), f32((u >> 10u) & 1023u), f32(u & 1023u)) / 1023.0 - 0.5) * 1.41421356;
  let big = sqrt(max(0.0, 1.0 - dot(r, r)));
  switch (u >> 30u) {
    case 0u: { return vec4f(big, r); }
    case 1u: { return vec4f(r.x, big, r.yz); }
    case 2u: { return vec4f(r.xy, big, r.z); }
    default: { return vec4f(r, big); }
  }
}
fn decodeNormal(en: vec2u) -> vec3f {
  let f2 = (vec2f(en) - 1.0) / 127.0 - 1.0;
  var nn = vec3f(f2.x, 1.0 - abs(f2.x) - abs(f2.y), f2.y);
  let w = max(-nn.y, 0.0);
  nn.x += select(w, -w, nn.x >= 0.0); nn.z += select(w, -w, nn.z >= 0.0);
  return normalize(nn);
}
struct Vertex { @builtin(position) position: vec4f, @location(0) p: vec3f, @location(1) @interpolate(flat, first) n: vec3f, @location(2) @interpolate(flat, first) hit: vec4i };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Vertex {
  var o: Vertex;
  let f = faces[i >> 2u];
  let part = (f.look >> 8u) & 255u; let at = parts[part];
  if (at.w <= 0) { o.position = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let p = posed[f.corners[i & 3u] & 0xffffffu].p;
  // (what a limb under it bulges by past its cloth stays under it: moved along its own ray, it stays where it is in the image)
  let cloth = at.w >= 65536;
  let z = dot(p, V.forward.xyz); let nearer = select(1.0, 1.0 - f32(at.x) * 1e-4 / max(length(p), 0.2), cloth);
  o.position = vec4f(dot(p, V.right.xyz) / V.forward.w - V.more.x * z, dot(p, V.up.xyz) / V.right.w + V.more.y * z, V.more.w * (z - V.more.z / nearer) / (V.more.w - V.more.z), z);
  o.p = p;
  // (its normal as a rigid object's: the stored one of its cell's block where its matter has one and it is seen from its side, else the face's)
  let first = posed[f.corners.x & 0xffffffu];
  let turn = turnOf(first.q);
  let side = f.corners.x >> 24u;
  var n = vec3f(0.0); n[side >> 1u] = select(-1.0, 1.0, (side & 1u) == 1u);
  let en = vec2u((f.look >> 16u) & 255u, f.look >> 24u);
  if (en.x != 0u) {
    let s = decodeNormal(en);
    if (dot(s, n) > -0.3 && dot(rotateQ(s, turn), normalize(first.p)) < -0.02) { n = s; }
  }
  o.n = rotateQ(n, turn);
  let cell = vec3i(vec3u(f.cell & 1023u, (f.cell >> 10u) & 1023u, f.cell >> 20u)) - select(at.xyz, vec3i(0), cloth);
  // (info: the cell's own level, its normal told, and for its brick the mark of a skin, or of a cloth)
  o.hit = vec4i(cell.x | ((at.w & 0x3ff) << 22u), cell.y | (((at.w >> 10u) & 0x3f) << 22u), cell.z | (i32(f.look & 255u) << 24u), select(0x10ffffff, 0x10fffffe, cloth));
  return o;
}
struct Seen { @location(0) a: vec4f, @location(1) b: vec4i };
@fragment fn fs(i: Vertex) -> Seen {
  return Seen(vec4f(i.n, length(i.p)), i.hit);
}
