struct Out { @builtin(position) p: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
  let x = f32((i << 1u) & 2u); let y = f32(i & 2u);
  return Out(vec4f(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0), vec2f(x, 1.0 - y));
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
fn tap(uv: vec2f, o: vec2f) -> vec3f { return textureSampleLevel(src, lin, uv + o / vec2f(textureDimensions(src)), 0.0).rgb; }
@fragment fn down(v: Out) -> @location(0) vec4f {
  let u = v.uv;
  let a = tap(u, vec2f(-2.0, -2.0)) + tap(u, vec2f(2.0, -2.0)) + tap(u, vec2f(-2.0, 2.0)) + tap(u, vec2f(2.0, 2.0));
  let b = tap(u, vec2f(0.0, -2.0)) + tap(u, vec2f(-2.0, 0.0)) + tap(u, vec2f(2.0, 0.0)) + tap(u, vec2f(0.0, 2.0));
  let c = tap(u, vec2f(-1.0, -1.0)) + tap(u, vec2f(1.0, -1.0)) + tap(u, vec2f(-1.0, 1.0)) + tap(u, vec2f(1.0, 1.0));
  return vec4f(clamp(tap(u, vec2f(0.0)) * 0.125 + a * 0.03125 + b * 0.0625 + c * 0.125, vec3f(0.0), vec3f(64.0)), 1.0);
}
@fragment fn up(v: Out) -> @location(0) vec4f {
  let u = v.uv;
  let a = tap(u, vec2f(-1.0, -1.0)) + tap(u, vec2f(1.0, -1.0)) + tap(u, vec2f(-1.0, 1.0)) + tap(u, vec2f(1.0, 1.0));
  let b = tap(u, vec2f(0.0, -1.0)) + tap(u, vec2f(-1.0, 0.0)) + tap(u, vec2f(1.0, 0.0)) + tap(u, vec2f(0.0, 1.0));
  return vec4f((tap(u, vec2f(0.0)) * 4.0 + b * 2.0 + a) / 16.0, 1.0);
}
