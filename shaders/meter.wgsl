struct Meter { info: vec4f };
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> E: array<f32, 4>;
@group(0) @binding(2) var<uniform> M: Meter;
var<workgroup> acc: array<f32, 256>;
@compute @workgroup_size(256) fn meter(@builtin(local_invocation_index) i: u32) {
  let size = vec2f(textureDimensions(image)); let g = (vec2f(f32(i % 16u), f32(i / 16u)) + 0.5) / 16.0;
  let c = textureLoad(image, vec2i(g * size), 0).rgb;
  acc[i] = log(max(dot(c, vec3f(0.2126, 0.7152, 0.0722)), 1e-4));
  workgroupBarrier();
  for (var k = 128u; k > 0u; k = k >> 1u) { if (i < k) { acc[i] += acc[i + k]; } workgroupBarrier(); }
  if (i == 0u) {
    let mean = exp(acc[0] / 256.0);
    let goal = mix(1.0, clamp(M.info.y / mean, 1.0, max(1.0, M.info.x)), select(1.0, smoothstep(M.info.w, 2.0 * M.info.w, mean), M.info.w > 0.0));
    E[0] = select(1.0, E[0] + (goal - E[0]) * M.info.z, M.info.x > 1.0 && E[0] > 0.0);
  }
}
