
@group(0) @binding(0) var src: texture_3d<f32>;
@group(0) @binding(1) var dst: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4) fn down(@builtin(global_invocation_id) id: vec3u) {
  var sum = vec4f(0.0);
  for (var z = 0; z < 2; z++) { for (var y = 0; y < 2; y++) { for (var x = 0; x < 2; x++) { sum += textureLoad(src, vec3i(id) * 2 + vec3i(x, y, z), 0); } } }
  textureStore(dst, id, sum * 0.125);
}