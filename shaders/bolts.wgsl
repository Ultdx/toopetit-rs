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

// A bolt (phase 32.5, `clouds.ts:boltShader`): each segment a ribbon facing the eye, at least a pixel and a half wide, added to the
// image, behind what stands before it.
@group(0) @binding(0) var<uniform> P: Params;
struct Bolt { @builtin(position) position: vec4f, @location(0) across: f32 };
fn project(p: vec3f) -> vec4f {
  let v = p - P.eye.xyz; let z = max(dot(v, P.forward.xyz), 1.0); let aspect = P.resolution.x / P.resolution.y;
  return vec4f(dot(v, P.right.xyz) / (P.fov * aspect * z), dot(v, P.up.xyz) / (P.fov * z), min(P.depthFar * (z - P.depthNear) / ((P.depthFar - P.depthNear) * z), 0.99999), z);
}
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) a: vec4f, @location(1) b: vec3f) -> Bolt {
  let end = array<f32, 6>(0.0, 0.0, 1.0, 1.0, 0.0, 1.0)[i]; let side = array<f32, 6>(-1.0, 1.0, -1.0, -1.0, 1.0, 1.0)[i];
  let pa = project(a.xyz); let pb = project(vec3f(a.w, b.x, b.y));
  let at = mix(pa, pb, end);
  let d = (pb.xy - pa.xy) * P.resolution; let n = vec2f(-d.y, d.x) / max(length(d), 1e-4);
  let wide = max(1.5, b.z * P.resolution.y / (2.0 * P.fov * at.w));
  var o: Bolt;
  o.position = vec4f(at.xy + n * side * wide * 2.0 / P.resolution, at.z, 1.0);
  o.across = side;
  return o;
}
// (alpha, its smallest kept, session 44: -60000, a pixel without history, as a grain's: the TAA blended a bolt of 0.45 s in at a tenth a frame, a
// dim streak growing until it was gone, reprojected at the sky's distance. Its size, the sky's: the water's mirror still takes it as the sky's,
// skyInImage. P.rainbow.z 0, the oracle's: the image's distance kept)
@fragment fn fs(i: Bolt) -> @location(0) vec4f {
  let k = 1.0 - i.across * i.across;
  return vec4f(vec3f(30.0, 32.0, 42.0) * k * k * max(P.flash.w, 0.15), select(65504.0, -60000.0, P.rainbow.z > 0.5));
}
