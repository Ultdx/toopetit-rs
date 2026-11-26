
@group(0) @binding(0) var map: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var billow: texture_storage_3d<rgba8unorm, write>;
fn hash2(x: i32, y: i32, mask: i32) -> f32 {
  var h = (u32(x & mask) * 1597334677u) ^ (u32(y & mask) * 3812015801u);
  h = (h ^ (h >> 16u)) * 2654435769u;
  return f32(h >> 16u) / 65535.0;
}
fn noise2(p: vec2f, mask: i32) -> f32 {
  let c = floor(p); let i = vec2i(c); let f = p - c; let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(i.x, i.y, mask), hash2(i.x + 1, i.y, mask), u.x), mix(hash2(i.x, i.y + 1, mask), hash2(i.x + 1, i.y + 1, mask), u.x), u.y);
}
// (cloudField of weather.ts: warped, three octaves, integer turns keeping the period)
fn field(p: vec2f) -> f32 {
  let warp = noise2(p + 7.0, 63) - 0.5;
  var q = p + vec2f(1.1, -0.7) * warp; var a = 0.5; var sum = 0.0; var total = 0.0;
  for (var o = 0; o < 3; o++) {
    sum += a * noise2(q, 63); total += a;
    q = mat2x2f(2.0, 1.0, -1.0, 2.0) * q + 11.0; a *= 0.47;
  }
  return sum / total;
}
// r: the coverage's field; g: where the towers are (blobs of 4 cells, the same period); b: the field's next two octaves, for the layer's edges.
@compute @workgroup_size(8, 8) fn bakeMap(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(map));
  let p = (vec2f(id.xy) + 0.5) / size * 64.0;
  let t = p / 4.0; let towers = (noise2(t, 15) * 0.7 + noise2(mat2x2f(2.0, 1.0, -1.0, 2.0) * t + 3.0, 15) * 0.3);
  let q = p * 4.0; let fine = noise2(q, 255) * 0.65 + noise2(mat2x2f(2.0, 1.0, -1.0, 2.0) * q + 5.0, 255) * 0.35;
  textureStore(map, id.xy, vec4f(field(p), towers, fine, 1.0));
}
fn hash3(c: vec3i, mask: i32) -> vec3f {
  var h = (u32(c.x & mask) * 1597334677u) ^ (u32(c.y & mask) * 3812015801u) ^ (u32(c.z & mask) * 2798796415u);
  h = (h ^ (h >> 16u)) * 2654435769u; let a = h;
  h = (h ^ (h >> 15u)) * 2246822519u; let b = h;
  h = (h ^ (h >> 13u)) * 3266489917u;
  return vec3f(f32(a >> 16u), f32(b >> 16u), f32(h >> 16u)) / 65535.0;
}
// 1 at a cell's point, 0 far from it: round billows.
fn cells(p: vec3f, n: i32) -> f32 {
  let q = p * f32(n); let c = vec3i(floor(q)); let f = q - floor(q); var d = 1.0;
  for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let o = vec3i(x, y, z); let r = vec3f(o) + hash3(c + o, n - 1) - f; d = min(d, dot(r, r));
  } } }
  return 1.0 - sqrt(d);
}
@compute @workgroup_size(4, 4, 4) fn bakeBillow(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec3f(id) + 0.5) / vec3f(textureDimensions(billow));
  textureStore(billow, id, vec4f(cells(p, 4) * 0.625 + cells(p, 8) * 0.25 + cells(p, 16) * 0.125, 0.0, 0.0, 1.0));
}