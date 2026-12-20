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
  entries: array<vec4f, 256>, looks: array<vec4f, 1024>, crownRows: array<vec4u, 64>,
};
// The palette (phase 20): an entry's look and matter, a look's colour.
fn entryLook(m: i32) -> i32 { return i32(P.entries[m].x); }
fn entryMatter(m: i32) -> i32 { return i32(P.entries[m].z); }
fn lookColor(l: i32) -> vec3f { return lookPart(l, 0).xyz; }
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
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(2) var objects: texture_2d<f32>;
@group(0) @binding(3) var hierarchy: texture_2d<f32>;
// Cells of the bricks (12.7, palette atlas): units of 128 words, a byte, two bits or a bit per cell.
@group(0) @binding(4) var<storage, read> atlas: array<u32>;
// Per brick: sub-block occupancy (xy), first unit << 2 | format (z), palette (w).
@group(0) @binding(5) var subblocks: texture_2d<u32>;
@group(0) @binding(6) var<storage, read> treeNodes: array<vec4i>;
@group(0) @binding(7) var<storage, read> treeRoots: array<i32>;
@group(0) @binding(8) var treeNormals: texture_2d_array<u32>;
// Smooth surface (phase 15), a byte per block of 2³ cells on the normals' rows: 0 unknown, 1 no plane (matter on two sides of
// the block), else the distance of the block's centre to the surface along its normal, (b - 128) / 48 cells.
@group(0) @binding(21) var treeSurface: texture_2d_array<u32>;
// Contact occlusion (phase 26.6), 4 bits per block of 2³ cells of the terrain's nodes of levels 0 and 1 on the normals' rows (two blocks a
// texel): 0 none known, else 1 + 14 × the share of the cells around its surface left open.
@group(0) @binding(23) var treeAo: texture_2d_array<u32>;
// Nodes a ray wanted finer without finding their children (phase 11.7): ids in a hashed table,
// read back by the page (TreeLod generates what is seen).
@group(0) @binding(9) var<storage, read_write> treeAsked: array<u32>;
// Conservative occupancy of each node's 4³ sub-blocks (its cells or any node under it), 64 bits.
@group(0) @binding(10) var<storage, read> treeMasks: array<vec4u>;
// Beams (12.6): distance (metres) before which the rays of the corners of each 8 × 8 tile meet nothing.
@group(0) @binding(11) var beam: texture_2d<f32>;
// Entry slots of the objects' trees (12.9): node id | level << 27, a grid per object (ObjectTrees).
@group(0) @binding(12) var<storage, read> objectSlots: array<i32>;
// Lighting cache of the previous frame: sun, sky and strongest light visibility, distance (-1: none).
@group(0) @binding(13) var lightCache: texture_2d<f32>;
// Lighting baked per block of 2³ of the terrain's nodes (bakeShader): per row 256 words, a block in 16 bits (sun, sky:
// 0…254), the same rows as the normals; valid for a node whose table entry has bit 28.
@group(0) @binding(14) var<storage, read_write> lightBake: array<u32>;
// Sky light propagated in a grid of 16 cm cells around the eye (skyGrid: r the light, g the cell's opacity), toroidal:
// read through a repeating linear sampler at tree voxel / 16 / dims.
@group(0) @binding(15) var skyGrid: texture_3d<f32>;
@group(0) @binding(16) var skySampler: sampler;
// The sun's light bounced off the ground (phase 26.4, P.extras.z its gain), rgb, in its own grid (half the fine one's resolution).
@group(0) @binding(22) var skyBounce: texture_3d<f32>;
// The sun's shadow map (phase 13, sunMap): per texel of a plane facing the sun, the distance from it to the first matter along the
// sun's rays (r32float), P.sunMapO its centre and texel size (m), U and V its axes and size (texels), L the light.
@group(0) @binding(17) var sunMap: texture_2d<f32>;
// The coarse light grid (1,28 m cells), read as the fine one (P.coarseLo base and on, P.coarseInfo dims and cell voxels, P.coarseWrap).
@group(0) @binding(18) var coarseGrid: texture_3d<f32>;
// The sun's far cascade (P.sunFar*, as P.sunMap*).
@group(0) @binding(19) var sunFar: texture_2d<f32>;
// The nearest torches' cubic shadow maps (r32float, 6 faces of 64² across, a torch per row of faces): per texel the distance from
// the light to the first matter in its direction.
@group(0) @binding(20) var torchMaps: texture_2d<f32>;
const TREE_ASKED: u32 = 16383u;
const TREE_ID: i32 = 2047;
// Frames over which a node just arrived replaces its parent (dither in screen space: no pop).
const TREE_FADE: i32 = 15;
var<private> treeDither: f32;
// Steps of the tree's walk for this pixel (diagnostic view 5).
var<private> treeSteps: i32;
var<private> viewSteps: i32;
// Of them, those of the kind or level that views 20 + kind and 40 + level count (STEP_KINDS, see stepKind).
var<private> kindSteps: i32;
// This pixel writes the nodes its rays ask for: one per 4 × 4 block, another one at each frame. A
// node wanted finer spans 16 cells of a pixel or more, and thousands of pixels writing the same id
// at once cost up to 3 ms per image (atomics on one address).
var<private> treeAsks: bool;
// Rays of the lighting (phase 9): cells rayDetail times coarser, chosen as if rayBias voxels farther
// (the view ray's distance to their origin), objects crossed from objT0 (m) like the terrain.
var<private> rayDetail: f32 = 1.0;
var<private> anyHit = false;
var<private> rayBias: f32 = 0.0;
var<private> objT0: f32 = 0.0;

// Lighting rays: their cells grow rayGrow times faster along them than the view's (fine at the surface they
// leave, coarse levels of the tree further on, the terrain's and the objects' alike).
var<private> rayGrow: f32 = 1.0;
// Lighting cache: the pixel's own value reprojected (cachedLight; w < 0: none), kept apart from the average of its
// neighbours that it shows.
var<private> cacheOwn: vec4f = vec4f(-1.0);
// (and the sum of the values averaged, w their count)
var<private> cacheSum: vec4f = vec4f(0.0);
// Share of the sky light's floor and of the least light (0 where the world's light stands for them).
var<private> ambient: f32 = 1.0;
const ROW_MASK: i32 = 2047;
const ROW_BITS: u32 = 11u;
fn obj(i: i32, id: i32) -> vec4f { return textureLoad(objects, vec2i(i, id), 0); }
fn smoothing(m: i32) -> f32 { return P.entries[m].y; }
// Does a ray of skipMat -2 (the light's) or -3 (a light's own, its cube map) go through matter m (P.entries[m].w: 1 transparent,
// 2 emitter)?
// Coarse terrain and stamped foliage use a separate byte map. A private or later
// world colour at the same byte keeps its own light, flags, matter and look.
fn crownRow(m: i32) -> u32 { return P.crownRows[m >> 2u][m & 3]; }
fn skipEntry(m: i32, skipMat: i32, coarse: bool) -> bool {
  if (skipMat > 0 && coarse) { return i32((crownRow(m) >> 8u) & 255u) == skipMat; }
  return m == skipMat;
}
fn cellFlags(m: i32, coarse: bool) -> u32 {
  if (coarse) { return crownRow(m); }
  return u32(P.entries[m].w);
}
fn skipThrough(m: i32, skipMat: i32, coarse: bool) -> bool { let f = cellFlags(m, coarse); return select((f & 1u) != 0u, (f & 3u) != 0u, skipMat == -3); }
// The far plants' crowns (crownRow(m): 64, the far canopy's own entries): cells of 2.56 m and more, made for what is seen from a kilometre on. Seen
// nearer while the finer nodes of a place are made, they stood in big cubes: air there, the ground under them seen
// as it was.
// (only where the walk stopped at a node whose finer ones are asked for and not there yet: a node coarse by the budget, or far off, keeps its
// crowns. Told by their size on the screen, 2.5 pixels, a forest coarse by a bound of the atlas lost them for good)
var<private> waiting: bool = false;
fn farCrownAir(m: i32, coarse: bool) -> bool {
  return waiting && coarse && (crownRow(m) & 64u) != 0u;
}
// A crown drawn in fronds near the eye (crownRow(m): 4): its matter is in no node of 1 or 2 cm, and air to the view's rays up to
// crownFrom (cm), then in fewer and fewer of its blocks of 8 cm up to crownTo (0: every other ray, which sees it everywhere, its shade
// and the light under it those of the whole crown). The blocks count from the tree's corner, which moves by whole roots.
var<private> crownFrom: f32; var<private> crownTo: f32;
fn crownAir(m: i32, coarse: bool, t: f32, v: vec3i) -> bool {
  if (t >= crownTo || (cellFlags(m, coarse) & 4u) == 0u) { return false; }
  let q = vec3u((v >> vec3u(3u)) & vec3i(511)); var h = (q.x * 1597334677u) ^ (q.y * 3812015801u) ^ (q.z * 2246822519u); h = (h ^ (h >> 15u)) * 2246822519u;
  return t < mix(crownFrom, crownTo, f32(h >> 16u) / 65535.0);
}
// The looks past the 256 of P.looks (the models with a palette of their own, own.rs): at the head of objectSlots, 20 words each: its four rows as
// P.looks has them, the word of its first layer and how many it has, its tile + 1 and 1 over its size.
fn ownRow(w: i32) -> vec4f { return bitcast<vec4f>(vec4i(objectSlots[w], objectSlots[w + 1], objectSlots[w + 2], objectSlots[w + 3])); }
// Row k of look l: every reading of a look an object may have goes by here (colour, variation; roughness, metal, opacity, intensity; tint, outline;
// glow, sway).
fn lookPart(l: i32, k: i32) -> vec4f { if (l < 256) { return P.looks[4 * l + k]; } return ownRow(20 * (l - 256) + 4 * k); }
// The look of cell matter m of object id: its palette's when it has one of its own (texel 1.w: the first of its 256 words + 1, the
// look of each cell), else the entry's. (What lets light through and what glows is told by P.entries[m].w for every object: own.rs.)
fn lookAt(m: i32, id: i32) -> i32 {
  if (id >= 0 && id != TREE_ID) { let at = i32(obj(1, id).w); if (at > 0) { return objectSlots[at - 1 + m]; } }
  return entryLook(m);
}
fn rotateQ(v: vec3f, q: vec4f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
fn boxRange(ro: vec3f, rd: vec3f, lo: vec3f, hi: vec3f) -> vec2f {
  let safe = vec3f(select(min(rd.x, -1e-8), max(rd.x, 1e-8), rd.x >= 0.0), select(min(rd.y, -1e-8), max(rd.y, 1e-8), rd.y >= 0.0), select(min(rd.z, -1e-8), max(rd.z, 1e-8), rd.z >= 0.0));
  let a = (lo - ro) / safe; let b = (hi - ro) / safe; let mn = min(a, b); let mx = max(a, b);
  return vec2f(max(max(mn.x, mn.y), mn.z), min(min(mx.x, mx.y), mx.z));
}
// Octahedral normal of two bytes (1…255 each, see encodeNormal in brick-tree.js).
fn decodeNormal(en: vec2u) -> vec3f {
  let f2 = (vec2f(en) - 1.0) / 127.0 - 1.0;
  var nn = vec3f(f2.x, 1.0 - abs(f2.x) - abs(f2.y), f2.y);
  let w = max(-nn.y, 0.0);
  nn.x += select(w, -w, nn.x >= 0.0); nn.z += select(w, -w, nn.z >= 0.0);
  return normalize(nn);
}
// The four words of a brick (row + 1): sub-block masks, address and format, palette.
fn brickInfo(brick: i32) -> vec4u {
  let b = brick - 1;
  return textureLoad(subblocks, vec2i(b & 255, b >> 8u), 0);
}
// Matter of cell v (its low 4 bits) of a brick: a byte (format 0), or an index into its palette of two
// bits (format 1) or one bit (format 2).
fn cellIn(info: vec4u, v: vec3i) -> i32 {
  let q = v & vec3i(15); let index = u32(q.x + (q.y << 4u) + (q.z << 8u));
  let fmt = info.z & 3u; let base = (info.z >> 2u) * 128u;
  if (fmt == 0u) { return i32((atlas[base + (index >> 2u)] >> ((index & 3u) * 8u)) & 255u); }
  let two = fmt == 1u;
  let w = atlas[base + select(index >> 5u, index >> 4u, two)];
  let k = (w >> select(index & 31u, (index & 15u) * 2u, two)) & select(1u, 3u, two);
  return i32((info.w >> (k * 8u)) & 255u);
}
fn voxelIn(brick: i32, v: vec3i) -> i32 { return cellIn(brickInfo(brick), v); }
// The 2³ block of cell v all air (phase 29.8), read in the brick's words: a bit a cell, rows y and y + 1 in one word, z + 1 in another
// (2 reads); two bits or a byte a cell, the 4 words of its rows (the palette's first empty entry is air: its entries fill in order).
fn blockAir(info: vec4u, v: vec3i) -> bool {
  let q = v & vec3i(14); let index = u32(q.x + (q.y << 4u) + (q.z << 8u));
  let fmt = info.z & 3u; let base = (info.z >> 2u) * 128u; let pal = info.w;
  if (fmt == 2u) {
    let mask = 0x30003u << (index & 31u); let want = select(mask, 0u, (pal & 255u) == 0u);
    return (atlas[base + (index >> 5u)] & mask) == want && (atlas[base + (index >> 5u) + 8u] & mask) == want;
  }
  var mask = 0xffffu << ((index & 3u) * 8u); var want = 0u; var at = base + (index >> 2u); var dy = 4u; var dz = 64u;
  if (fmt == 1u) {
    let k = select(select(select(3u, 2u, ((pal >> 16u) & 255u) == 0u), 1u, ((pal >> 8u) & 255u) == 0u), 0u, (pal & 255u) == 0u);
    mask = 0xfu << ((index & 15u) * 2u); want = ((k | (k << 2u)) << ((index & 15u) * 2u)) & mask; at = base + (index >> 4u); dy = 1u; dz = 16u;
  }
  return (atlas[at] & mask) == want && (atlas[at + dy] & mask) == want && (atlas[at + dz] & mask) == want && (atlas[at + dy + dz] & mask) == want;
}
// A hit: distance (m), matter, object slot (TREE_ID: the terrain), normal (world), cell centre and size
// (m, in the tree's frame), voxel of the cell, its brick, level and stored normal (info).
struct Hit { t: f32, material: i32, id: i32, n: vec3f, local: vec3f, cell: f32, voxel: vec3i, info: i32 };
// Hit.info: brick (row + 1, or 0) | level << 24 | normal stored << 28 | lighting baked << 29.
fn hitBrick(h: Hit) -> i32 { return h.info & 0xffffff; }
fn hitLevel(h: Hit) -> i32 { return (h.info >> 24u) & 15; }
// A brick tree to walk (phase 11, objects 12.9): the terrain's (root < 0: a grid of root slots,
// toroidal) or an object's (one root of level R). Positions are voxels of the tree from base (the
// eye's voxel, integers from the CPU in double precision) plus frac; rot takes world directions
// into the tree's frame; [lo, hi) its box (voxels); id the slot of its hits; normals: stored
// normals for every matter (1), the smooth ones (0) or none (-1). An object's rays start at its entry
// slots (grid of level Rg from objectSlots[slots]); the terrain's at its roots (Rg = R).
struct TreeView { base: vec3i, root: i32, frac: vec3f, R: i32, rot: vec4f, lo: vec3f, id: i32, hi: vec3f, normals: i32, grid: vec3i, Rg: i32, slots: i32, crowns: bool };
fn terrainView() -> TreeView {
  var w: TreeView;
  w.base = P.treeEye.xyz; w.frac = P.treeEyeFrac.xyz; w.root = -1; w.R = P.treeGrid.w; w.rot = vec4f(0.0, 0.0, 0.0, 1.0);
  w.lo = vec3f(0.0); w.hi = vec3f(P.treeGrid.xyz * (16 << u32(P.treeGrid.w))); w.id = TREE_ID; w.normals = select(0, 1, P.treeSmooth > 0); w.Rg = P.treeGrid.w; w.crowns = true;
  return w;
}
// The ray goes down while the cells are larger than its pixel and the child is there, up through the
// parents when it leaves a node, crossing empty cells, 4³ sub-blocks and empty nodes in one step. Fills
// hit when it finds matter (not skipMat) before hit.t.
// Positions along the ray are voxels from the eye's voxel; cells and nodes are integers from the tree's
// corner. From the corner, a float held ~0.004 voxel 300 m away: the small steps past a boundary did not
// move the point (20 wasted steps per boundary) and a ray parallel to a cell plane stayed on it to the
// step limit.
// From t0 (voxels: the beam's distance). beam > 0: the beam pass (12.6): it stops, conservatively, at
// the first 4³ sub-block holding matter at any level once sub-blocks are below beam × t (masks), or at
// a node without children the pixel's ray would ask for (it must still meet it).
// objects: a literal at each call, so that each copy keeps only its own parts (entry slots, or the
// terrain's roots, buried nodes and asks): one walk for both cost 10 to 20 % of the terrain's time.
// The detailed brick (row + 1) of the terrain's tree at level k holding tree voxel v, else 0 (a coarser leaf, a uniform node,
// nothing there).
fn treeBrickAt(v: vec3i, k: i32) -> i32 {
  let R = P.treeGrid.w; let rc = v >> vec3u(u32(R + 4));
  if (any(rc < vec3i(0)) || any(rc >= P.treeGrid.xyz)) { return 0; }
  let slot = (rc + P.treeWrap.xyz) % P.treeGrid.xyz;
  var node = treeRoots[slot.x + P.treeGrid.x * (slot.y + P.treeGrid.y * slot.z)];
  if (node <= 0) { return 0; }
  var level = R;
  // (bounded by the tree's depth, a uniform: D3D does not unroll it, 16 copies of the step cost 0.3 ms near the ground)
  for (var i = 0; i <= R; i++) {
    let n = treeNodes[node];
    if (level == k) { return max(n.x, 0); }
    if (n.y == 0) { return 0; }
    let o = (v >> vec3u(u32(level) + 3u)) & vec3i(1);
    node = n.y + o.x + 2 * o.y + 4 * o.z; level -= 1;
  }
  return 0;
}
// The level-0 detailed brick (row + 1) of object id holding its voxel v, else 0: objPage's walk bounded by its entry slot's level (a
// uniform, not unrolled: objPage's 16 steps cost 0.4 ms on a rock seen near).
fn objBrickAt(id: i32, v: vec3i) -> i32 {
  let s = obj(0, id); let grid = vec3i(s.xyz); let sc = v >> vec3u(u32(s.w) + 4u);
  if (any(v < vec3i(0)) || any(sc >= grid)) { return 0; }
  let entry = objectSlots[i32(obj(6, id).w) + sc.x + grid.x * (sc.y + grid.y * sc.z)];
  var node = entry & 0x7ffffff; var level = entry >> 27u; let top = level;
  for (var i = 0; i <= top; i++) {
    let n = treeNodes[node];
    if (level == 0) { return max(n.x, 0); }
    if (n.y == 0) { return 0; }
    let o = (v >> vec3u(u32(level) + 3u)) & vec3i(1);
    node = n.y + o.x + 2 * o.y + 4 * o.z; level -= 1;
  }
  return 0;
}
// Smooth surface (phase 15): the normal at cell point pc (cells of the brick in row b0, its origin lo in voxels, level k)
// interpolated between the centres of the 8 nearest blocks of 2³, those facing like fallback only; blocks of a neighbouring brick
// read in it (the terrain's tree, or an object's level-0 bricks: id, its slot; not found: left out). A normal constant per block
// is a facet of two cells, and the sun's penumbra, compared with each facet's plane, drew zig-zags along the terraces; stopped at
// the brick's edge, a seam every brick.
fn blendNormal(b0: i32, pc: vec3f, fallback: vec3f, lo: vec3i, k: i32, id: i32) -> vec3f {
  let u = pc * 0.5 - 0.5;
  let q = vec3i(floor(u)); let f = u - vec3f(q);
  // One neighbouring brick read, across the face nearest the point that its blocks reach past (a walk per corner, unrolled by
  // D3D in the 8 of them, cost +20 % near the ground); the corners in other bricks are left out.
  let out = vec3i(q > vec3i(6)) - vec3i(q < vec3i(0));
  // (only where its blocks weigh at least 15 %: within 0.35 block of the face, a third of the walks)
  let face = abs(u - select(vec3f(-0.5), vec3f(7.5), out > vec3i(0)));
  let gap = select(vec3f(9.0), face, (out != vec3i(0)) & (face < vec3f(0.35)));
  var off = vec3i(0);
  if (gap.x < 9.0 || gap.y < 9.0 || gap.z < 9.0) {
    if (gap.x <= gap.y && gap.x <= gap.z) { off = vec3i(out.x, 0, 0); } else if (gap.y <= gap.z) { off = vec3i(0, out.y, 0); } else { off = vec3i(0, 0, out.z); }
  }
  var other = -1;
  
  var s = vec3f(0.0);
  for (var c = 0; c < 8; c++) {
    let o = vec3i(c & 1, (c >> 1u) & 1, c >> 2u); let qq = q + o;
    let co = vec3i(qq > vec3i(7)) - vec3i(qq < vec3i(0));
    var row = b0;
    if (any(co != vec3i(0))) { row = select(-1, other, all(co == off)); }
    if (row < 0) { continue; }
    let lq = qq - co * 8;
    let en = textureLoad(treeNormals, vec2i(lq.x + (lq.y << 3u) + (lq.z << 6u), row & ROW_MASK), row >> ROW_BITS, 0).xy;
    let nk = decodeNormal(en);
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
    s += nk * select(0.0, w, en.x != 0u && dot(nk, fallback) > 0.0);
  }
  return select(fallback, normalize(s), dot(s, s) > 1e-6);
}
// The blended normal of a view's hit on a plane (bit 30 of its info), once per pixel after the trace (in the walk, its registers
// cost the whole walk: +25 % near the ground); an object's in its frame (texels 2: its rotation, 4: the eye's voxel, 7: its
// fraction).
fn surfaceNormal(h: Hit, ro: vec3f, rd: vec3f) -> vec3f {
  let level = hitLevel(h); let size = f32(1 << u32(level));
  let lo = (h.voxel >> vec3u(u32(level) + 4u)) << vec3u(u32(level) + 4u);
  if (h.id == TREE_ID) {
    let pos = (ro + rd * h.t - P.eye.xyz) * 100.0 + P.treeEyeFrac.xyz;
    return blendNormal(hitBrick(h) - 1, (pos - vec3f(lo - P.treeEye.xyz)) / size, h.n, lo, level, -1);
  }
  let rot = obj(2, h.id); let back = vec4f(-rot.xyz, rot.w);
  let pos = rotateQ(ro + rd * h.t - P.eye.xyz, back) * 100.0 + obj(7, h.id).xyz;
  return rotateQ(blendNormal(hitBrick(h) - 1, (pos - vec3f(lo - vec3i(obj(4, h.id).xyz))) / size, rotateQ(h.n, back), lo, level, h.id), rot);
}
// View 8 (phase 15): the branch of the smooth surface that drew each pixel, as a colour through the normal (grey: no stored
// normal path, red: no normal, green: normal facing away, yellow: plane not used, blue: surface unknown, magenta: no plane,
// cyan: met before the cell, white: in the cell, half red or green: after a plane missed). Off in the shader by default (its
// variable cost registers in the walk): set to true to look.
const SURFACE_VIEW = false;
// Views 20 + kind and 40 + level (phase 29.8): view 6's count, and in blue the share of the view ray's steps of that kind (0 a root
// not there, 1 a clear sub-block of a node, 2 its clear 3³ box, 3 an empty node, 4 an empty 4³ sub-block of a brick, 5 an empty 2³
// block of air, 6 one empty cell, 7 the hit; views 30 and 31, the node climbs and descents, blue in eighths of a step) or at that level.
// Off in the shader by default (a variable in the walk costs its registers): true to look.
const STEP_KINDS = false;
fn stepKind(k: i32, level: i32) { if (P.view - 20 == k || P.view - 40 == level) { kindSteps += 1; } }
fn treeTrace(view: TreeView, roM: vec3f, rdW: vec3f, hit: ptr<function, Hit>, t0: f32, beam: f32, skipMat: i32, objects: bool) {
  let base = view.base;
  let ro = rotateQ(roM - P.eye.xyz, view.rot) * 100.0 + view.frac;
  let rd = rotateQ(rdW, view.rot);
  let R = view.R; let rootShift = u32(R + 4); let rootSize = 16 << u32(R);
  let safe = select(min(rd, vec3f(-1e-9)), max(rd, vec3f(1e-9)), rd >= vec3f(0.0));
  let inv = 1.0 / safe;
  let gridLo = view.lo - vec3f(base); let gridHi = view.hi - vec3f(base);
  let a = (gridLo - ro) * inv; let b = (gridHi - ro) * inv;
  // (a thousandth of a voxel inside: entering on a face of an object's box, rounding put the point
  // outside its root, where the walk stops; and a two-millionth of t, as each step below: a sun map's rays start 150 m (near) to
  // 750 m (far) from the window, where a thousandth of a voxel is under a float's step, and whole rows of the far map entered
  // outside the roots and met nothing: the far shadows gone one map in two, session 70)
  var t = max(max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z)), t0);
  t += 1e-3 + t * 2e-6;
  let end = min(min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z)), (*hit).t * 100.0);
  if (t > end) { return; }
  let e = ro + rd * t; let edge = min(abs(e - gridLo), abs(e - gridHi));
  var normal = vec3f(0.0, -sign(rd.y), 0.0);
  if (edge.x < edge.y && edge.x < edge.z) { normal = vec3f(-sign(rd.x), 0.0, 0.0); } else if (edge.z < edge.y) { normal = vec3f(0.0, 0.0, -sign(rd.z)); }
  
  var node = -1; var level = R; var lo = vec3i(0);
  // Last node asked for by this ray (it crosses many cells of a node without children).
  var asked = -1;
  let ahead = step(vec3f(0.0), rd);
  // (the masks without the crowns, after the others)
  let nearMasks = i32(arrayLength(&treeMasks) >> 1u);
  for (var i = 0; i < 1024; i++) {
    if (t > end) { break; }
    treeSteps += 1;
    let p = ro + rd * t;
    let v = vec3i(floor(p)) + base;
    loop {
      if (node < 0) { break; }
      if (all(v >= lo) && all(v < lo + vec3i(16 << u32(level)))) { break; }
      // (from a root or an entry slot's level: the next one is looked up, never climbed to)
      if (level >= select(view.R, view.Rg, objects)) { node = -1; break; }
      node = treeNodes[node].z & 0x7fffffff; level += 1; if (STEP_KINDS) { stepKind(10, -1); }
      lo = lo & vec3i(~((16 << u32(level)) - 1));
    }
    if (node < 0) {
      let rc = v >> vec3u(rootShift);
      if (objects) {
        // An object: its entry slot.
        let sc = v >> vec3u(u32(view.Rg) + 4u);
        if (any(v < vec3i(0)) || any(sc >= view.grid)) { break; }
        let entry = objectSlots[view.slots + sc.x + view.grid.x * (sc.y + view.grid.y * sc.z)];
        node = entry & 0x7ffffff; level = entry >> 27u; lo = (v >> vec3u(u32(level) + 4u)) << vec3u(u32(level) + 4u);
      } else {
        if (any(rc < vec3i(0)) || any(rc >= P.treeGrid.xyz)) { break; }
        let slot = (rc + P.treeWrap.xyz) % P.treeGrid.xyz;
        node = treeRoots[slot.x + P.treeGrid.x * (slot.y + P.treeGrid.y * slot.z)]; level = R; lo = rc << vec3u(rootShift);
        if (node <= 0) {
          // Root not there yet: its whole box is crossed.
          let boundary = vec3f(lo - base) + ahead * f32(rootSize);
          let ts = (boundary - p) * inv;
          if (STEP_KINDS) { stepKind(0, R); }
          t += max(min(ts.x, min(ts.y, ts.z)), 0.0) + 1e-3 + t * 2e-6; node = -1; continue;
        }
      }
    }
    var clear = false; var beamHit = false; var wide = false; waiting = false;
    loop {
      let n = treeNodes[node];
      // A buried node (bit 29, all under the relief) seen from outside: cells P.treeEyeFrac.w times
      // larger, as the selection does (the rays asked for those nodes forever: ~128 ids per readback
      // and 2 ms per image on the caves).
      // (the view's rays only: a lighting ray leaving a cave floor saw the cave's buried nodes as solid coarse
      // cells, the floor of a large cavity was black from afar and lit from near)
      // (growing from 1 at 8 m to P.treeEyeFrac.w, as the selection does with the node's distance, never more than t:
      // a cavity open to the sky was drawn in blocks of 8 cm a few metres away)
      let detail = P.treeDetail * rayDetail * select(1.0, clamp(t / 800.0, 1.0, P.treeEyeFrac.w), !objects && (n.w & (1 << 29u)) != 0 && rayDetail == 1.0);
      let tLod = t * rayGrow + rayBias;
      if (beam > 0.0) {
        if (n.y == 0 && (n.w & (1 << 30u)) != 0 && f32(1 << u32(level)) > tLod * detail) { beamHit = true; break; }
        let sb = (v - lo) >> vec3u(u32(level) + 2u); let bit = sb.x + (sb.y << 2u) + (sb.z << 4u);
        let mk = treeMasks[node]; let word = select(mk.y, mk.x, bit < 32);
        if (((word >> u32(bit & 31)) & 1u) == 0u) { clear = true; wide = (P.treeFlags & 32) != 0 && ((select(mk.w, mk.z, bit < 32) >> u32(bit & 31)) & 1u) != 0u; break; }
        if (n.y == 0 || level == 0 || f32(4 << u32(level)) <= t * beam) { beamHit = true; break; }
        let half = 8 << u32(level);
        let o = select(vec3i(0), vec3i(1), v - lo >= vec3i(half));
        node = n.y + o.x + 2 * o.y + 4 * o.z; level -= 1; lo += o * half;
        continue;
      }
      if (level == 0 || f32(1 << u32(level)) <= tLod * detail) { break; }
      if (n.y == 0) {
        // Finer wanted, no children: asked for (when the node can have some, bit 30 of .w).
        waiting = (n.w & (1 << 30u)) != 0;
        if (!objects && (n.w & (1 << 30u)) != 0 && treeAsks && node != asked) { treeAsked[(u32(node) * 2654435761u) & TREE_ASKED] = u32(node); asked = node; }
        break;
      }
      // Sub-block empty at every finer level: crossed here, without going down.
      if ((P.treeFlags & 4) != 0) {
        let sb = (v - lo) >> vec3u(u32(level) + 2u); let bit = sb.x + (sb.y << 2u) + (sb.z << 4u);
        let mk = treeMasks[node + select(0, nearMasks, view.crowns && t < crownFrom)]; let word = select(mk.y, mk.x, bit < 32);
        // (.zw: the sub-blocks whose 3³ box of sub-blocks is clear too, crossed as a whole)
        if (((word >> u32(bit & 31)) & 1u) == 0u) { clear = true; wide = (P.treeFlags & 32) != 0 && ((select(mk.w, mk.z, bit < 32) >> u32(bit & 31)) & 1u) != 0u; break; }
      }
      // (bit 31: a node with a crown drawn in fronds, whose finer nodes hold its wood alone; a ray that sees the crowns stops there)
      if (level == 2 && n.w < 0 && t >= crownFrom) { break; }
      let half = 8 << u32(level);
      let o = select(vec3i(0), vec3i(1), v - lo >= vec3i(half));
      let child = n.y + o.x + 2 * o.y + 4 * o.z;
      // Arriving: the parent still shows on the pixels whose dither exceeds its children's age.
      let age = P.treeFrame - (n.w & 0x0fffffff);
      if ((P.treeFlags & 2) != 0 && age >= 0 && age < TREE_FADE && treeDither * f32(TREE_FADE) >= f32(age)) { break; }
      node = child; level -= 1; lo += o * half; if (STEP_KINDS) { stepKind(11, -1); }
    }
    if (beamHit) { (*hit).t = t * 0.01; (*hit).id = view.id; return; }
    let n = treeNodes[node];
    let c = (v - lo) >> vec3u(u32(level));
    // The sign marks native edit rows. A generated root still has parent -1.
    let coarseCrown = view.crowns && level >= 2 && n.z >= -1;
    var m = 0; var skipLo = lo; var skip = vec3i(16 << u32(level));
    if (clear) {
      let sb = c >> vec3u(2u); let bmin = select(sb, max(sb - 1, vec3i(0)), wide); let bmax = select(sb + 1, min(sb + 2, vec3i(4)), wide);
      skip = (bmax - bmin) << vec3u(u32(level) + 2u); skipLo = lo + (bmin << vec3u(u32(level) + 2u));
      if (STEP_KINDS) { stepKind(select(1, 2, wide), level); }
    }
    else if (n.x > 0) {
      let info = brickInfo(n.x);
      m = cellIn(info, c);
      // (skipMat -2: the light's rays go through every transparent look; -3 also through the emitters, a light's own: phase 20.2)
      if (skipEntry(m, skipMat, coarseCrown) || farCrownAir(m, coarseCrown) || (skipMat <= -2 && skipThrough(m, skipMat, coarseCrown)) || (view.crowns && crownAir(m, coarseCrown, t, v))) { m = 0; }
      if (m == 0) {
        let bits = info.xy;
        let sb = c >> vec3u(2u); let bit = sb.x + (sb.y << 2u) + (sb.z << 4u);
        let word = select(bits.y, bits.x, bit < 32);
        if (((word >> u32(bit & 31)) & 1u) == 0u) { skip = vec3i(4 << u32(level)); skipLo = lo + (sb << vec3u(u32(level) + 2u)); if (STEP_KINDS) { stepKind(4, level); } }
        // (an empty 2³ block of air: crossed in one step, phase 29.8; a fifth of the steps across sparse foliage)
        else if ((P.treeFlags & 256) != 0 && blockAir(info, c)) { skip = vec3i(2 << u32(level)); skipLo = lo + ((c & vec3i(~1)) << vec3u(u32(level))); if (STEP_KINDS) { stepKind(5, level); } }
        else { skip = vec3i(1 << u32(level)); skipLo = lo + (c << vec3u(u32(level))); if (STEP_KINDS) { stepKind(6, level); } }
      }
    } else if (n.x < 0 && !skipEntry(-n.x, skipMat, coarseCrown) && !farCrownAir(-n.x, coarseCrown) && !(skipMat <= -2 && skipThrough(-n.x, skipMat, coarseCrown)) && !(view.crowns && crownAir(-n.x, coarseCrown, t, v))) { m = -n.x; }
    if (m > 0 && coarseCrown) { m = i32((crownRow(m) >> 8u) & 255u); }
    if (STEP_KINDS && m > 0) { stepKind(7, level); } else if (STEP_KINDS && !clear && n.x == 0) { stepKind(3, level); }
    // Stored normal of the cell's block of 2³ (smooth matter), else the face.
    var hn = normal; var stored = 0;
    if (m > 0) {
      if (n.x > 0 && P.smoothOn > 0 && (view.normals > 0 || (view.normals == 0 && smoothing(m) > 0.0))) {
        let q = c >> vec3u(1u); let b0 = n.x - 1;
        let en = textureLoad(treeNormals, vec2i(q.x + (q.y << 3u) + (q.z << 6u), b0 & ROW_MASK), b0 >> ROW_BITS, 0).xy;
        if (en.x != 0u) {
          let nn = decodeNormal(en);
          if (dot(nn, normal) > -0.3 && (!objects || dot(nn, rd) < -0.02)) { hn = nn; stored = 1; }
        }
      }
    }
    let tHit = t;

    if (m > 0) {
      if (tHit > end) { return; }
      // (view 8: which branch of the smooth surface drew the pixel, as a colour through the normal; see shade)
      /*if (SURFACE_VIEW && P.view == 8) { hn = (vec3f(f32(why & 1), f32((why >> 1u) & 1), f32((why >> 2u) & 1)) * 2.0 - 1.0) * select(1.0, 0.5, why >= 9) + select(vec3f(0.0), vec3f(0.5), why == 0); }*/
      let cellM = f32(1 << u32(level)) * 0.01;
      (*hit).t = tHit * 0.01; (*hit).material = m; (*hit).id = view.id; (*hit).n = rotateQ(hn, vec4f(-view.rot.xyz, view.rot.w));
      (*hit).local = (vec3f(v >> vec3u(u32(level))) + 0.5) * cellM; (*hit).cell = cellM; (*hit).voxel = v;
      (*hit).info = max(n.x, 0) | (level << 24u) | (stored << 28u) | (select(0, 1, (n.w & (1 << 28u)) != 0) << 29u);
      return;
    }
    // (a full cell the surface misses: crossed like an empty one)
    
    let boundary = vec3f(skipLo - base) + ahead * vec3f(skip);
    let ts = (boundary - p) * inv;
    let dt = min(ts.x, min(ts.y, ts.z));
    if (ts.x <= ts.y && ts.x <= ts.z) { normal = vec3f(-sign(rd.x), 0.0, 0.0); } else if (ts.y <= ts.z) { normal = vec3f(0.0, -sign(rd.y), 0.0); } else { normal = vec3f(0.0, 0.0, -sign(rd.z)); }
    
    t += max(dt, 0.0) + 1e-3 + t * 2e-6;
  }
}
// The terrain's tree first (the objects then only look nearer than its hit), then the objects through
// their BVH (leaves: object slots), each its own tree (12.9). Two calls of treeTrace: through the
// objects' call, the terrain's values were per pixel instead of uniform (its walk 10 to 20 % slower).
fn trace(ro: vec3f, rd: vec3f, skip: i32, skipMat: i32, maxT: f32, t0: f32) -> Hit {
  var hit: Hit; hit.t = maxT; hit.material = 0; hit.id = -1; hit.n = vec3f(0.0, 1.0, 0.0); hit.local = vec3f(0.0); hit.cell = 0.01; hit.voxel = vec3i(0); hit.info = 0;
  if (P.treeCorner.w > 0.0 && skip != TREE_ID) { treeTrace(terrainView(), ro, rd, &hit, t0 * 100.0, 0.0, skipMat, false); }
  var node = 0;
  for (var visit = 0; visit < 4096; visit++) {
    var id = -1;
    loop {
      if (node >= P.treeSize) { break; }
      let lo = textureLoad(hierarchy, vec2i(0, node), 0); let hi = textureLoad(hierarchy, vec2i(1, node), 0);
      let range = boxRange(ro, rd, lo.xyz, hi.xyz);
      if (range.y < max(0.0, range.x) || range.x > hit.t) { node = i32(lo.w); continue; }
      let leaf = i32(hi.w); node++;
      if (leaf >= 0 && leaf != skip) { id = leaf; break; }
    }
    // (a ray to the sun: what it met is all it wants to know)
    if (id < 0 || (anyHit && hit.id >= 0)) { break; }
    var view: TreeView;
    let slots = obj(0, id); let rotation = obj(2, id); let eye = obj(4, id); let lo = obj(5, id); let hi = obj(6, id); let f = obj(7, id);
    view.base = vec3i(eye.xyz); view.frac = f.xyz; view.root = i32(eye.w); view.R = i32(lo.w); view.rot = vec4f(-rotation.xyz, rotation.w);
    view.lo = lo.xyz * 100.0; view.hi = hi.xyz * 100.0; view.id = id; view.grid = vec3i(slots.xyz); view.Rg = i32(slots.w); view.slots = i32(hi.w); view.normals = select(-1, i32(f.w), (P.treeFlags & 8) != 0); view.crowns = obj(3, id).x > 0.0;
    treeTrace(view, ro, rd, &hit, objT0 * 100.0, 0.0, skipMat, true);
  }
  return hit;
}
// Smooth matter of objects (6a) without a stored normal (changing volumes: soft bodies deformed, water,
// dust; bricks whose normals are not computed yet): gradient of the neighbouring smooth matter, once
// per pixel, at level 0 only.
// Content of the level-0 brick holding voxel v of an object's tree (row + 1, -matter, 0), down from its
// entry slot (s: grid of the slots and their level, at: the first); a uniform node above level 0
// answers for its whole box, a detailed one 0.
fn objPage(s: vec4f, at: i32, v: vec3i) -> i32 {
  let grid = vec3i(s.xyz); let sc = v >> vec3u(u32(s.w) + 4u);
  if (any(v < vec3i(0)) || any(sc >= grid)) { return 0; }
  let entry = objectSlots[at + sc.x + grid.x * (sc.y + grid.y * sc.z)];
  var node = entry & 0x7ffffff; var level = entry >> 27u;
  for (var k = 0; k < 16; k++) {
    let n = treeNodes[node];
    if (n.y == 0 || level == 0) { return select(n.x, 0, level > 0 && n.x > 0); }
    let o = (v >> vec3u(u32(level) + 3u)) & vec3i(1);
    node = n.y + o.x + 2 * o.y + 4 * o.z; level -= 1;
  }
  return 0;
}
// Gradient of matter from pairs of opposite neighbours at distance r around a voxel (13 directions).
// The neighbours span at most 2 × 2 × 2 bricks.
fn pairGradient(voxel: vec3i, r: i32, s: vec4f, at: i32, dims: vec3i, every: f32) -> vec3f {
  var g = vec3f(0.0);
  let b0 = (voxel - vec3i(r)) >> vec3u(4u);
  var pg: array<i32, 8>;
  for (var c = 0; c < 8; c++) { pg[c] = objPage(s, at, (b0 + vec3i(c & 1, (c >> 1u) & 1, c >> 2u)) << vec3u(4u)); }
  for (var k = 0; k < 13; k++) {
    let o = (vec3i(k % 3, (k / 3) % 3, k / 9) - vec3i(1)) * r;
    var s = 0.0;
    for (var side = 0; side < 2; side++) {
      let v = select(voxel - o, voxel + o, side == 0);
      let d = (v >> vec3u(4u)) - b0;
      let brick = pg[d.x + 2 * d.y + 4 * d.z];
      var m = 0;
      if (brick != 0 && all(v >= vec3i(0)) && all(v < dims)) { if (brick > 0) { m = voxelIn(brick, v); } else { m = -brick; } }
      if (m > 0 && (every > 0.0 || smoothing(m) > 0.0)) { s += select(-1.0, 1.0, side == 0); }
    }
    g -= vec3f(o) * s / dot(vec3f(o), vec3f(o));
  }
  return g;
}
fn smoothNormal(h: Hit) -> vec3f {
  let mode = obj(7, h.id);
  if ((h.info >> 28u) != 0 || hitLevel(h) != 0 || mode.w < 0.0 || (mode.w == 0.0 && smoothing(h.material) == 0.0)) { return h.n; }
  let rotation = obj(2, h.id); let s = obj(0, h.id); let shape = obj(1, h.id); let at = i32(obj(6, h.id).w);
  let dims = vec3i(shape.xyz);
  let q = h.voxel & vec3i(15);
  var g = vec3f(0.0);
  if (hitBrick(h) > 0 && all(q > vec3i(0)) && all(q < vec3i(15))) {
    // Inside the hit brick: its 26 neighbouring cells (one brick read).
    let info = brickInfo(hitBrick(h));
    for (var r = 0; r < 9; r++) {
      var o = vec3i(-1, r % 3 - 1, r / 3 - 1);
      for (var dx = 0; dx < 3; dx++) {
        o.x = dx - 1;
        if (all(o == vec3i(0))) { continue; }
        let m = cellIn(info, q + o);
        if (m > 0 && (mode.w > 0.0 || smoothing(m) > 0.0)) { g -= vec3f(o) / f32(o.x * o.x + o.y * o.y + o.z * o.z); }
      }
    }
  } else {
    g += pairGradient(h.voxel, 1, s, at, dims, mode.w);
  }
  // Wider (smoothOn 2): the neighbours at distance 2 as well, half weight. Steps of 1 cm wider than
  // the 3 × 3 × 3 neighbourhood (gentle slopes) showed as regular bands.
  if (P.smoothOn > 1) { g += pairGradient(h.voxel, 2, s, at, dims, mode.w); }
  if (dot(g, g) < 0.01) { return h.n; }
  let n = rotateQ(normalize(g), rotation);
  return select(h.n, n, dot(n, h.n) > -0.3);
}
// A hash of a whole cell (p: whole numbers, exact in a float up to 16 km in cm). (session 70: the sine of a dot product of the cell, times 43758, of cells
// 10 m from the origin had 497 values over 4 096 cells on the RTX 2070, 13 at 1 km: the sine of 1e5 to 1e8 keeps no fraction in f32)
fn pcg3(c: vec3i) -> u32 {
  var v = bitcast<vec3u>(c) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v.x;
}
fn hash3(p: vec3f) -> f32 { return f32(pcg3(vec3i(p)) >> 8u) / 16777216.0; }

// The clouds' cover over a point toward the sun (phase 32.2), 0 to 1: where its ray meets their layer in the grid of their field the
// page keeps (P.cloudGrid: the four corners of each cell; P.cloudGridAt: its corner in metres, a cell), read once per pixel, out of the ray's loop. The field interpolated,
// then its edge: the shape of the clouds stays sharp on cells of 100 m. Its ramp, from 0.03 under their edge to 0.14 over it, is about what the clouds drawn
// (clouds.ts, density: 1 700 m thick at 0.012 per metre) let through straight up (session 94).
fn cloudCover(p: vec3f) -> f32 {
  let l = P.sunDir.xyz; if (l.y <= 0.02) { return 0.0; }
  let on = p.xz + l.xz / (l.y + 0.08) * (P.cloudShape.x - p.y);
  let g = clamp((on - P.cloudGridAt.xy) / P.cloudGridAt.z, vec2f(0.0), vec2f(31.0 - 0.001));
  let c = floor(g); let f = g - c; let u = f * f * (3.0 - 2.0 * f); let i = i32(c.x) + i32(c.y) * 32;
  let k = P.cloudGrid[i]; let n = mix(mix(k.x, k.y, u.x), mix(k.z, k.w, u.x), u.y);
  let e = cloudEdge(mix(P.clouds.x, P.frontTo.x, cloudFront(on)));
  return smoothstep(e - 0.03, e + 0.14, n);
}
// Sky seen along rd: with a view distance (P.fogEnd > 0), the fog colour at the horizon up to the sky
// colour above; else the sky colour alone (indoor scenes). With a time of day: glow around a low sun,
// its disc, stars at night.
fn skyColor(rd: vec3f) -> vec3f {
  if (P.fogEnd <= 0.0) { return P.sky.xyz; }
  var c = mix(fogLight(rd), P.sky.xyz, smoothstep(-0.02, 0.4, rd.y));
  let toSun = max(dot(rd, P.sun.xyz), 0.0);
  c += P.horizon.xyz * pow(toSun, 6.0) * (1.0 - smoothstep(0.0, 0.5, rd.y)) * 0.8;
  c += vec3f(4.0, 3.4, 2.6) * P.sun.w * smoothstep(0.9993, 0.9997, toSun);
  if (P.horizon.w > 0.0 && rd.y > 0.0) {
    let q = floor(rd * 400.0); let star = step(0.9975, hash3(q));
    // (the brightest first, few of them, the others little by little as the night comes; the same at dawn: all at once, they came in a blink)
    let bright = hash3(q + 3.0); let late = 0.9 * (1.0 - bright);
    c += vec3f(0.6, 0.62, 0.7) * star * smoothstep(late, late + 0.1, P.horizon.w) * smoothstep(0.0, 0.2, rd.y) * (0.5 + 0.5 * bright);
  }
  // The moon at night (P.sunDir: the light, the moon's direction once the stars are out): a pale disc of ~2.4°,
  // darker at its limb, over the stars, and a faint halo.
  if (P.horizon.w > 0.0) {
    let r = acos(clamp(dot(rd, P.sunDir.xyz), -1.0, 1.0)) / 0.021; let disc = smoothstep(1.0, 0.9, r);
    c = mix(c, vec3f(0.82, 0.85, 0.94) * (0.7 + 0.3 * sqrt(max(0.0, 1.0 - r * r))) * 1.5, disc * P.horizon.w);
    c += vec3f(0.5, 0.55, 0.7) * 0.06 * exp(-r * 0.3) * P.horizon.w;
  }
  return c;
}
// Point light i at a point: its colour times attenuation and facing (0 out of its reach).
fn pointLight(i: i32, point: vec3f, n: vec3f) -> vec3f {
  let L = P.lightPos[i].xyz - point; let d = length(L); let a = clamp(1.0 - d / P.lightPos[i].w, 0.0, 1.0);
  return P.lightColor[i].xyz * a * a * (0.25 + 0.75 * max(0.0, dot(n, L / max(d, 1e-4))));
}
// A near torch's light reaching point p (normal n) from its cubic shadow map (slot P.lightColor[i].w - 1): the face and texel of
// the direction from the light, the point's distance against the 4 texels around (a soft edge of a texel); 1 for another light.
fn torchVis(i: i32, p: vec3f, n: vec3f) -> f32 {
  let slot = i32(P.lightColor[i].w) - 1;
  if (slot < 0) { return 1.0; }
  let d = p + n * 0.03 - P.lightPos[i].xyz; let ad = abs(d); let dist = length(d);
  var face = 0; var sc = -d.z; var tc = -d.y; var ma = ad.x;
  if (ad.x >= ad.y && ad.x >= ad.z) { face = select(1, 0, d.x > 0.0); sc = select(d.z, -d.z, d.x > 0.0); }
  else if (ad.y >= ad.z) { face = select(3, 2, d.y > 0.0); sc = d.x; tc = select(-d.z, d.z, d.y > 0.0); ma = ad.y; }
  else { face = select(5, 4, d.z > 0.0); sc = select(-d.x, d.x, d.z > 0.0); tc = -d.y; ma = ad.z; }
  let uv = clamp((vec2f(sc, tc) / ma * 0.5 + 0.5) * 64.0 - 0.5, vec2f(0.0), vec2f(62.999));
  let o = vec2i(face * 64, slot * 64); let k = vec2i(floor(uv)); let f = fract(uv);
  let lim = dist - 0.04 - dist * 0.03;
  let a = select(0.0, 1.0, lim <= textureLoad(torchMaps, o + k, 0).r); let b = select(0.0, 1.0, lim <= textureLoad(torchMaps, o + k + vec2i(1, 0), 0).r);
  let c = select(0.0, 1.0, lim <= textureLoad(torchMaps, o + k + vec2i(0, 1), 0).r); let e = select(0.0, 1.0, lim <= textureLoad(torchMaps, o + k + vec2i(1, 1), 0).r);
  return mix(mix(a, b, f.x), mix(c, e, f.x), f.y);
}
// The point light lighting the point the most (its shadow is traced), or -1.
fn strongestLight(point: vec3f, n: vec3f) -> i32 {
  var best = -1; var most = 0.02;
  for (var i = 0; i < 16; i++) {
    if (i >= P.lightCount) { break; }
    // (a near torch has its shadow map: no ray)
    if (P.lightColor[i].w > 0.0) { continue; }
    let c = pointLight(i, point, n); let l = c.x + c.y + c.z;
    if (l > most) { most = l; best = i; }
  }
  return best;
}
// The specular of a look (phase 20.2, options.specular): GGX of roughness r and reflectance f0 for light direction l seen from v
// (its radiance times this; n·l in it), and the sky's by the split sum (Karis' fit of the environment's BRDF).
fn ggx(n: vec3f, v: vec3f, l: vec3f, r: f32, f0: vec3f) -> vec3f {
  let nl = dot(n, l);
  if (nl <= 0.0) { return vec3f(0.0); }
  let hv = normalize(v + l); let nv = max(dot(n, v), 1e-3); let nh = max(dot(n, hv), 0.0); let vh = max(dot(v, hv), 0.0);
  let a = max(r * r, 0.002); let a2 = a * a; let d = nh * nh * (a2 - 1.0) + 1.0; let k = (r + 1.0) * (r + 1.0) * 0.125;
  let g = nl / (nl * (1.0 - k) + k) / (nv * (1.0 - k) + k);
  return (f0 + (1.0 - f0) * pow(1.0 - vh, 5.0)) * (a2 / (3.14159265 * d * d) * g * 0.25);
}
fn envBrdf(f0: vec3f, r: f32, nv: f32) -> vec3f {
  let q = r * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
  let a = min(q.x * q.x, exp2(-9.28 * nv)) * q.x + q.y; let ab = vec2f(-1.04, 1.04) * a + q.zw;
  return f0 * ab.x + ab.y;
}
// Colour of a hit (sky when none), lit by the sun or moon (sunVis: its shadow), the sky (skyVis: open
// to it), the point lights (the strongest one shadowed when lightVis is 0).
fn shade(h: Hit, point: vec3f, rd: vec3f, sunVis: f32, skyVis: f32, lightVis: f32, picked: i32) -> vec3f {
  if (h.id < 0) { return skyColor(rd); }
  let look = lookAt(h.material, h.id);
  // (an emitter shows its light: the lamp's look, and any look given an emission, phase 20.2)
  let glow = lookPart(look, 3).xyz;
  if (look == 13 || (P.looksOn.z > 0.0 && any(glow > vec3f(0.0)))) { return glow * max(lookPart(look, 1).w, 1.0); }
  var base = lookColor(look);
  base *= 0.965 + 0.07 * hash3(floor(h.local / h.cell));
  // (a look that varies, phase 32.10: read at the point touched, in metres, the same at every level of detail: plaques, tufts faded as they
  // come under the pixel, cell by cell at 1 cm faded sooner; a moving object's in its own frame, no pattern sliding over it: h.local is
  // already in metres, as the cell; read times 0.01, an object's pattern was 100 times too big, its grain blocks of a metre)
  
  if (look == 3) { base *= 0.8 + 0.2 * sin(h.local.x * 70.0 + sin(h.local.z * 15.0)); }
  if (look == 8 && abs(h.n.y) > 0.8 && point.y < 0.1) { let f = abs(fract(point.xz * 2.0) - 0.5); base = vec3f(0.12, 0.16, 0.19) * (1.0 - 0.32 * step(0.483, max(f.x, f.y))); }
  if (P.view == 1) { let b = floor(h.local / (h.cell * 16.0)); base = 0.15 + 0.55 * vec3f(hash3(b), hash3(b + 7.0), hash3(b + 17.0)); }
  if (P.view == 2) { let stress = obj(3, h.id).w; base = mix(vec3f(0.055, 0.5, 0.32), vec3f(0.95, 0.08, 0.02), clamp(stress * 2.0, 0.0, 1.0)); }
  if (P.view == 4 || P.view == 8) { return h.n * 0.5 + 0.5; }
  if (P.view == 3) { let k = select(f32(h.id) + 64.0 * f32(hitLevel(h)), 50.0 + f32(hitLevel(h)), h.id == TREE_ID); base = 0.25 + 0.6 * vec3f(hash3(vec3f(k)), hash3(vec3f(k + 3.0)), hash3(vec3f(k + 9.0))); }
  // (snow on what faces up under the open sky, phase 32.4: its depth against what hides the ground, in patches at first; its look: no cell changes yet)
  
  var contact = 1.0;
  if (P.extra.y > 0.0 && h.n.y > 0.5) { contact = 0.8 + 0.2 * smoothstep(0.0, 0.13, point.y); }
  // Sun (or moon) with its shadow; sky light from above (less on walls and undersides), a tenth of it where the
  // sky is hidden (caves, under overhangs: the light bounced inside; without it a cavity seen from afar was a
  // black stain), plus the least light.
  // (leaves in the wind, phase 32.8: their normal stirred, fast in the gusts, and no cell moved; only a scene that has a wind)
  var lightN = h.n;
  
  let sunlight = P.sunColor.xyz * max(0.0, dot(lightN, P.sunDir.xyz)) * sunVis;
  // (P.image.y of it near, a tenth from 20 to 60 m away: from near, a deep tunnel was never dark; from afar, a cavity
  // without it was a black stain)
  // (with the light grids (ambient 0), still P.coarseWrap.w of it from 20 to 60 m: a cave seen from afar is no black stain)
  let floorLight = max(mix(P.image.y, max(P.image.y, 0.1), smoothstep(20.0, 60.0, h.t)) * ambient, P.coarseWrap.w * smoothstep(20.0, 60.0, h.t));
  let skylight = P.skyLight.xyz * (0.75 + 0.25 * h.n.y) * (floorLight + (1.0 - floorLight) * skyVis) + vec3f(P.lighting.x * ambient);
  // Specular (phase 20.2, options.specular): a look polished (roughness under 1) or metallic, its diffuse part less its metal, the
  // sun's highlight in its shadow, the sky in its reflected direction where the sky reaches (blurred toward the sky's light as it
  // roughens), the point lights' highlights.
  let lp = lookPart(look, 1);
  let shiny = P.looksOn.x > 0.0 && (lp.x < 0.999 || lp.y > 0.0);
  var f0 = vec3f(0.04); var spec = vec3f(0.0); let v = -rd;
  if (shiny) {
    f0 = mix(vec3f(0.04), base, lp.y);
    spec = ggx(h.n, v, P.sunDir.xyz, lp.x, f0) * P.sunColor.xyz * sunVis * contact;
    let env = mix(skyColor(reflect(rd, h.n)), P.skyLight.xyz, lp.x * lp.x) * (floorLight + (1.0 - floorLight) * skyVis);
    spec += env * envBrdf(f0, lp.x, max(dot(h.n, v), 1e-3));
    base *= 1.0 - lp.y;
  }
  var result = base * (sunlight + skylight) * contact + spec;
  for (var i = 0; i < 16; i++) {
    if (i >= P.lightCount) { break; }
    let lit = pointLight(i, point, h.n) * select(1.0, lightVis, i == picked) * torchVis(i, point, h.n) * select(1.0, P.skyGridLo.w / 4.0, P.lightColor[i].w > 0.0);
    result += base * lit;
    if (shiny) { let L = normalize(P.lightPos[i].xyz - point); result += lit * ggx(h.n, v, L, lp.x, f0) / max(0.25 + 0.75 * max(0.0, dot(h.n, L)), 0.25); }
  }
  if (P.highlightOn > 0) {
    if (h.id == P.selected) { result += vec3f(0.02, 0.075, 0.043); }
    if (P.cursor.w > 0.0 && distance(point, P.cursor.xyz) < P.cursor.w) { result = mix(result, vec3f(1.0, 0.85, 0.4), 0.2); }
  }
  return result;
}
// Interleaved gradient noise (frame-shifted with TAA): the jitter of the lighting rays.
fn ign(q: vec2f) -> f32 { return fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715)))); }
// A direction at cos c from unit vector a, turned by phi around it.
fn around(a: vec3f, c: f32, phi: f32) -> vec3f {
  let t = normalize(select(cross(a, vec3f(0.0, 1.0, 0.0)), cross(a, vec3f(1.0, 0.0, 0.0)), abs(a.y) > 0.9));
  let b = cross(a, t); let s = sqrt(max(0.0, 1.0 - c * c));
  return normalize(a * c + (t * cos(phi) + b * sin(phi)) * s);
}
struct FrameOut { @location(0) color: vec4f, @location(1) light: vec4f, @builtin(frag_depth) depth: f32 };
// Lighting cache: the visibilities found for point p (normal n) in the previous frames, through the
// previous camera (P.prevEye.w > 1: the cache is on), averaged over that pixel and its 4 neighbours whose
// cached point is on the same surface (within a few cells of its plane: the jitter moves the
// pixel's point, a lot on grazing surfaces, and an edge's pixel can fall on the other side); w = -0.5:
// only a neighbour at a similar distance (borrowed until this pixel's tile traces); -1: nothing; -2: in the shadow
// of a moving object.
// Is point p in the shadow of a moving object (its bounding sphere swept away from the sun)?
fn moverShade(p: vec3f) -> bool {
  for (var k = 0; k < 8; k++) {
    if (f32(k) >= P.moverInfo.x) { break; }
    let m = P.movers[k]; let toward = p - m.xyz;
    let along = clamp(-dot(toward, P.sunDir.xyz), 0.0, P.moverInfo.y);
    if (length(toward + P.sunDir.xyz * along) < m.w) { return true; }
  }
  return false;
}
// A point in the shadow of an actor or a moving body (P.sunBoxes: the rectangles of their silhouettes seen from the sun, around the eye, as
// the planner's axes), phase 30: the same on every frame, no noise.
fn bodyShade(p: vec3f) -> bool {
  let d = p - P.eye.xyz; let q = vec2f(dot(d, P.sunBoxU.xyz), dot(d, P.sunBoxV.xyz));
  for (var k = 0; k < i32(P.moverInfo.x); k++) { let b = P.sunBoxes[k]; if (all(q >= b.xy) && all(q <= b.zw)) { return true; } }
  return false;
}
// A point of a Vogel disc (k of n, radius 1) turned by rot turns.
fn vogel(k: i32, n: i32, rot: f32) -> vec2f { let r = sqrt((f32(k) + 0.5) / f32(n)); let a = f32(k) * 2.3999632 + rot * 6.2831853; return r * vec2f(cos(a), sin(a)); }
// One tap of a sun's map at uv (texel space): the share of the 4 texels around it whose depth reaches z.
fn sunTap(t: texture_2d<f32>, uv: vec2f, z: f32, size: f32) -> f32 {
  let q = clamp(uv, vec2f(0.0), vec2f(size - 1.001)); let i = vec2i(floor(q)); let f = fract(q);
  let a = select(0.0, 1.0, z <= textureLoad(t, i, 0).r); let b = select(0.0, 1.0, z <= textureLoad(t, i + vec2i(1, 0), 0).r);
  let c = select(0.0, 1.0, z <= textureLoad(t, i + vec2i(0, 1), 0).r); let e = select(0.0, 1.0, z <= textureLoad(t, i + vec2i(1, 1), 0).r);
  return mix(mix(a, b, f.x), mix(c, e, f.x), f.y);
}
// The sun's visibility in one map at point p (normal n): x the visibility (-1 outside the map), y how far inside it (1 beyond its
// last tenth: blended with the next cascade there, no line where they meet). p moved a texel and a half along its normal (no
// shadow of a surface on itself). Soft edges: the blockers within most texels (a blocker 25 m away's penumbra, 2 to 32 texels;
// none: lit, 7 reads), their mean distance times the sun's size (V.w) the penumbra's radius, from a texel to most, 8 taps of 4
// texels over it turned by rot (the pixel's noise, averaged by the TAA); each tap against the receiver's plane there (a slope
// shadowed itself under wide taps). (a texel's soft edge alone: shadows cut sharp, a cave's mouth went from sunlit to black at
// once; at most 8 texels, 75 cm, a crater's shadow still cut sharp across its floor; 12 taps: +1,8 to 2,8 ms a frame)
fn sunMapIn(t: texture_2d<f32>, p: vec3f, n: vec3f, O: vec4f, U: vec4f, V: vec4f, L: vec4f, rot: f32) -> vec2f {
  let texel = O.w; let size = U.w; let most = clamp(V.w * 25.0 / texel, 2.0, 32.0);
  // (moved out along its normal by more as the light grazes it, phase 30h.9: a texel of 9 cm covers 2 m of ground under a sun at 3°,
  // the penumbra's taps found the ground itself, bands of acne moving with the map)
  let d = p + n * texel * (1.5 + 1.5 * (1.0 - clamp(dot(n, L.xyz), 0.0, 1.0))) - O.xyz;
  let uv = vec2f(dot(d, U.xyz), dot(d, V.xyz)) / texel + size * 0.5 - 0.5;
  if (any(uv < vec2f(1.0)) || any(uv > vec2f(size - 2.0))) { return vec2f(-1.0, 0.0); }
  let depth = -dot(d, L.xyz) - texel - 0.02;
  let inside = clamp(min(min(uv.x, uv.y), min(size - uv.x, size - uv.y)) / (0.1 * size), 0.0, 1.0);
  // (the receiver's plane: its depth changes by g per texel; grazing planes held to 4 times the texel per texel)
  let g = vec2f(dot(n, U.xyz), dot(n, V.xyz)) / max(dot(n, L.xyz), 0.25) * texel;
  var sum = 0.0; var count = 0.0;
  for (var k = 0; k < 7; k++) {
    let o = select(vogel(k - 1, 6, rot) * most, vec2f(0.0), k == 0); let z = depth + dot(o, g);
    let v = textureLoad(t, vec2i(clamp(round(uv + o), vec2f(0.0), vec2f(size - 1.0))), 0).r;
    if (v < z) { sum += z - v; count += 1.0; }
  }
  if (count == 0.0) { return vec2f(1.0, inside); }
  let w = clamp(sum / count * V.w / texel, 1.0, most);
  var vis = 0.0;
  for (var k = 0; k < 8; k++) { let o = vogel(k, 8, rot + 0.37) * w; vis += sunTap(t, uv + o, depth + dot(o, g), size); }
  // (without the TAA, P.jitter.w 2: in a penumbra, 8 more taps half a turn on; the noise stays still and its dots showed)
  if (P.jitter.w > 1.5 && vis > 0.0 && vis < 8.0) {
    for (var k = 0; k < 8; k++) { let o = vogel(k, 8, rot + 0.87) * w; vis += sunTap(t, uv + o, depth + dot(o, g), size); }
    return vec2f(vis / 16.0, inside);
  }
  return vec2f(vis / 8.0, inside);
}
// The sun's visibility from its maps: the near cascade, else (and over its last tenth) the far one, else (beyond them) no shadow;
// -1 without maps. rot: the pixel's noise (turns the taps).
fn sunMapVis(p: vec3f, n: vec3f, rot: f32) -> f32 {
  if (P.sunMapV.w <= 0.0) { return -1.0; }
  let a = sunMapIn(sunMap, p, n, P.sunMapO, P.sunMapU, P.sunMapV, P.sunMapL, rot);
  if (a.x >= 0.0 && (a.y >= 1.0 || P.sunFarV.w <= 0.0)) { return a.x; }
  if (P.sunFarV.w <= 0.0) { return -1.0; }
  let b = sunMapIn(sunFar, p, n, P.sunFarO, P.sunFarU, P.sunFarV, P.sunFarL, rot);
  let far = select(1.0, b.x, b.x >= 0.0);
  return select(far, mix(far, a.x, a.y), a.x >= 0.0);
}
// The cascades chained (phase 30h.9, P.sunFarL.w > 0): the near map's rays start sunMapHeight m up the light; where its ray to p
// starts, the far map says whether the light got there (one bilinear tap). A low sun behind a hill farther than that: the hill
// shadowed the ground beyond the near map and not in it, large shadows coming and going as the near map followed the eye. Read by
// the view after its loop (only there: inside the loop the code cost 1,1 ms of the ray pass), 1 where the near map does not reach.
fn sunChain(p: vec3f) -> f32 {
  if (P.sunFarV.w <= 0.0 || P.sunFarL.w <= 0.0 || P.sunMapV.w <= 0.0) { return 1.0; }
  let near = p - P.sunMapO.xyz; let at = vec2f(dot(near, P.sunMapU.xyz), dot(near, P.sunMapV.xyz)) / P.sunMapO.w + P.sunMapU.w * 0.5;
  if (any(at < vec2f(1.0)) || any(at > vec2f(P.sunMapU.w - 2.0))) { return 1.0; }
  let start = p + P.sunMapL.xyz * (-dot(near, P.sunMapL.xyz));
  let d = start - P.sunFarO.xyz; let texel = P.sunFarO.w; let size = P.sunFarU.w;
  let uv = vec2f(dot(d, P.sunFarU.xyz), dot(d, P.sunFarV.xyz)) / texel + size * 0.5 - 0.5;
  if (any(uv < vec2f(1.0)) || any(uv > vec2f(size - 2.0))) { return 1.0; }
  return sunTap(sunFar, uv, -dot(d, P.sunFarL.xyz) - 2.0 * texel, size);
}
// A light grid at point p (normal n, read off along it): its sky and torches, and how far inside its window (0 at its edge, 1 six
// cells in). cubic: a cubic B-spline over the cells around (8 filtered reads): the coarse grid's cells of 1,28 m read linearly
// drew a far torch's light, gone within 3 cells, in big facets.
// (fade: the cells over which it fades out across its window's sides; phase 30h.11: the fine grid over P.grids.x (gridFade): over 6,
// a line 13 m from the eye where the coarse grid, its cells of 1,28 m not stopped by the crowns, took over, lighter at night)
fn gridAt(t: texture_3d<f32>, p: vec3f, n: vec3f, lo: vec4f, info: vec4f, wrap: vec4f, off: f32, cubic: bool, fade: f32) -> vec3f {
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + (p + n * off - P.eye.xyz) * 100.0) / info.w; let rel = q - lo.xyz;
  let side = min(min(rel.x, rel.z), min(info.x - rel.x, info.z - rel.z)); let height = min(rel.y, info.y - rel.y);
  let edge = clamp(min((side - 2.0) / fade, (height - 2.0) / 6.0), 0.0, 1.0);
  if (edge <= 0.0) { return vec3f(0.0); }
  let at = q + wrap.xyz;
  if (!cubic) { let g = textureSampleLevel(t, skySampler, at / info.xyz, 0.0); return vec3f(g.r, g.g, edge); }
  let c = at - 0.5; let i = floor(c); let f = c - i; let f2 = f * f; let f3 = f2 * f;
  let w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0; let w1 = (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0;
  let w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0; let w3 = f3 / 6.0;
  let g0 = w0 + w1; let g1 = w2 + w3; let h0 = (i - 0.5 + w1 / g0) / info.xyz; let h1 = (i + 1.5 + w3 / g1) / info.xyz;
  var sum = vec2f(0.0);
  for (var k = 0; k < 8; k++) {
    let o = vec3<bool>((k & 1) != 0, (k & 2) != 0, (k & 4) != 0);
    let w = select(g0, g1, o); let u = select(h0, h1, o);
    sum += w.x * w.y * w.z * textureSampleLevel(t, skySampler, u, 0.0).rg;
  }
  return vec3f(sum, edge);
}
// The local occlusion from the fine grid's cells (P.skyGridInfo.w: its strength): the share of full cells around the point lifted a
// cell and a half along its normal, there and 1,5 cells around it across the normal (5 filtered reads), faded out at the window's
// edge. Smooth and right at once (the occlusion per block of 2³ had to wait for its turn and was darker along the nodes' edges where
// a neighbour was of another level: a grid of seams on cave floors).
fn gridOcclusion(p: vec3f, n: vec3f) -> f32 {
  if (P.skyGridInfo.w <= 0.0) { return 1.0; }
  let dims = P.skyGridInfo.xyz;
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + (p + n * 0.24 - P.eye.xyz) * 100.0) / 16.0; let rel = q - P.skyGridLo.xyz;
  let edge = clamp((min(min(rel.x, rel.y), min(rel.z, min(min(dims.x - rel.x, dims.y - rel.y), dims.z - rel.z))) - 2.0) / 6.0, 0.0, 1.0);
  if (edge <= 0.0) { return 1.0; }
  let t1 = normalize(cross(n, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.7))) * 1.5; let t2 = cross(n, t1);
  let at = q + P.skyGridWrap.xyz;
  var full = textureSampleLevel(skyGrid, skySampler, at / dims, 0.0).a;
  full += textureSampleLevel(skyGrid, skySampler, (at + t1) / dims, 0.0).a + textureSampleLevel(skyGrid, skySampler, (at - t1) / dims, 0.0).a;
  full += textureSampleLevel(skyGrid, skySampler, (at + t2) / dims, 0.0).a + textureSampleLevel(skyGrid, skySampler, (at - t2) / dims, 0.0).a;
  return 1.0 - P.skyGridInfo.w * edge * full / 5.0;
}
fn gridLight(p: vec3f, n: vec3f) -> vec2f {
  var sky = 1.0; var torch = 0.0;
  let f = gridAt(skyGrid, p, n, vec4f(P.skyGridLo.xyz, 1.0), vec4f(P.skyGridInfo.xyz, 16.0), P.skyGridWrap, 0.12, false, P.grids.x);
  // (the coarse grid only where the fine one does not cover the point)
  if (P.coarseLo.w > 0.0 && f.z < 1.0) { let c = gridAt(coarseGrid, p, n, P.coarseLo, P.coarseInfo, P.coarseWrap, 0.7, P.coarseLo.w > 1.5, 6.0); sky = mix(sky, c.x, c.z); torch = c.y * c.z; }
  sky = mix(sky, f.x, f.z); torch = mix(torch, f.y, f.z);
  return vec2f(sky, torch * P.skyGridLo.w / 4.0);
}
// The sun's bounce at point p (normal n, phase 26.4): its grid's, half the fine one's resolution (cell mod its dims: a repeating
// read), faded at the fine window's edge, times P.extras.z; it comes up from the sunlit ground, so it lights what faces down and
// sideways (ceilings, walls, the underside of overhangs and crowns) and not the ground itself (a floor lit by its own light).
fn gridBounce(p: vec3f, n: vec3f) -> vec3f {
  if (P.extras.z <= 0.0) { return vec3f(0.0); }
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + (p + n * 0.12 - P.eye.xyz) * 100.0) / 16.0; let rel = q - P.skyGridLo.xyz; let dims = P.skyGridInfo.xyz;
  let edge = clamp((min(min(rel.x, rel.y), min(rel.z, min(min(dims.x - rel.x, dims.y - rel.y), dims.z - rel.z))) - 2.0) / 6.0, 0.0, 1.0);
  if (edge <= 0.0) { return vec3f(0.0); }
  return textureSampleLevel(skyBounce, skySampler, (q + P.skyGridWrap.xyz) / dims, 0.0).rgb * (edge * P.extras.z * clamp(0.5 - 0.5 * n.y, 0.0, 1.0));
}
// The contact occlusion of a terrain hit (phase 26.6, treeAo; P.extras.w its strength): read at levels 0 and 1 only, faded out over the
// distances where the rays stop at level 1 (none at level 2: the grid of seams of worldAo came from nodes of different levels).
fn contactAo(h: Hit) -> f32 {
  let level = hitLevel(h); let b = hitBrick(h);
  if (P.extras.w <= 0.0 || h.id != TREE_ID || level > 1 || b <= 0) { return 1.0; }
  let w = select(1.0, 1.0 - smoothstep(2.0, 4.0, (h.t * 100.0 - f32(P.treeWrap.w)) * P.treeDetail), level == 1);
  if (w <= 0.0) { return 1.0; }
  let row = b - 1; let q = ((h.voxel >> vec3u(u32(level))) & vec3i(15)) >> vec3u(1u); let blk = q.x + (q.y << 3u) + (q.z << 6u);
  let a = (textureLoad(treeAo, vec2i(blk >> 1u, row & ROW_MASK), row >> ROW_BITS, 0).x >> (4u * u32(blk & 1))) & 15u;
  return select(mix(1.0, f32(a - 1u) / 14.0, w * P.extras.w), 1.0, a == 0u);
}
fn cachedLight(p: vec3f, n: vec3f) -> vec4f {
  if (P.prevEye.w < 1.5) { return vec4f(-1.0); }
  // (nothing reused in the shadow of a moving object: a falling tree's shadow was updated tile by tile, a grid of
  // black squares)
  if (moverShade(p)) { return vec4f(-2.0); }
  let d = p - P.prevEye.xyz; let z = dot(d, P.prevForward.xyz);
  if (z <= 1e-4) { return vec4f(-1.0); }
  let aspect = P.prevRight.w; let fov = P.prevForward.w; let reach = length(d);
  let hp = vec2f(dot(d, P.prevRight.xyz) / (z * fov * aspect), dot(d, P.prevUp.xyz) / (z * fov));
  // (the cache's own size: it may be the previous one, the frame budget changed the rays' size)
  let res = vec2f(textureDimensions(lightCache));
  let q0 = vec2i(floor(vec2f(hp.x * 0.5 + 0.5, 0.5 - hp.y * 0.5) * res));
  var borrow = vec4f(-1.0); var sum = vec4f(0.0);
  // (P.fogColor.w modulo 100 >= 10: the 4 diagonal neighbours too)
  let around = select(5, 9, P.fogColor.w % 100.0 >= 10.0);
  for (var k = 0; k < 9; k++) {
    if (k >= around) { break; }
    var o = vec2i(0);
    if (k > 0 && k < 5) { o = select(vec2i(select(-1, 1, (k & 1) == 0), 0), vec2i(0, select(-1, 1, (k & 1) == 0)), k > 2); }
    else if (k >= 5) { o = vec2i(select(-1, 1, (k & 1) == 0), select(-1, 1, k > 6)); }
    let q = q0 + o;
    if (any(q < vec2i(0)) || any(vec2f(q) >= res)) { continue; }
    let v = textureLoad(lightCache, q, 0);
    if (v.w < 0.0) { continue; }
    // The point cached: along the previous camera's ray through that pixel's centre.
    let uv = (vec2f(q) + 0.5) / res;
    let c = vec2f((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0);
    let pc = P.prevEye.xyz + normalize(P.prevForward.xyz + fov * (c.x * P.prevRight.xyz + c.y * P.prevUp.xyz)) * v.w;
    let gap = pc - p;
    // (those on the same surface averaged: the noise of one ray per pixel filtered over its neighbours)
    if (abs(dot(gap, n)) < 0.004 * reach + 0.01 && length(gap) < 0.05 * reach + 0.02) { sum += vec4f(v.xyz, 1.0); if (k == 0) { cacheOwn = vec4f(v.xyz, reach); } }
    // (else, the nearest one at a similar distance, borrowed until this pixel's tile traces: misses
    // scattered along every edge made most GPU waves trace)
    else if (borrow.w < 0.0 && abs(v.w - reach) < 0.25 * reach) { borrow = vec4f(v.xyz, -0.5); }
  }
  cacheSum = sum;
  return select(borrow, vec4f(sum.xyz / max(sum.w, 1.0), reach), sum.w > 0.0);
}

struct GridPass { lo: vec4i, dims: vec4i, wrap: vec4i, prev: vec4i, decay: vec4f, bounce: vec4f };
@group(1) @binding(0) var gridSrc: texture_3d<f32>;
@group(1) @binding(1) var gridDst: texture_storage_3d<rgba8unorm, write>;
@group(1) @binding(2) var<uniform> G: GridPass;
@group(1) @binding(3) var emit: texture_3d<f32>;
@group(1) @binding(4) var<storage, read_write> above: array<f32>;
// The sun's bounce's seeds (phase 26.4, G.bounce.x on: the fine grid): per cell of the bounce's grid (half the fine one's, cell
// mod its dims), the colour of the sunlit ground under it (packed, the brightest of its columns'), cleared every frame.
@group(1) @binding(5) var<storage, read_write> seeds: array<atomic<u32>>;
fn gridMod(a: vec3i, n: vec3i) -> vec3i {
  let r = a - (a / n) * n;
  return select(r, r + n, r < vec3i(0));
}
// Matter of the terrain's tree at voxel v (tree voxels), in the deepest resident node down to level lv.
fn matterAt(v: vec3i, lv: i32) -> i32 {
  let R = P.treeGrid.w; let rc = v >> vec3u(u32(R + 4));
  if (any(v < vec3i(0)) || any(rc >= P.treeGrid.xyz)) { return 0; }
  let slot = (rc + P.treeWrap.xyz) % P.treeGrid.xyz;
  var node = treeRoots[slot.x + P.treeGrid.x * (slot.y + P.treeGrid.y * slot.z)];
  if (node <= 0) { return 0; }
  var level = R;
  for (var k = 0; k < 16; k++) {
    let n = treeNodes[node];
    if (level <= lv || n.y == 0) {
      if (n.x > 0) { return cellIn(brickInfo(n.x), (v >> vec3u(u32(level))) & vec3i(15)); }
      return max(-n.x, 0);
    }
    let o = (v >> vec3u(u32(level) + 3u)) & vec3i(1);
    node = n.y + o.x + 2 * o.y + 4 * o.z; level -= 1;
  }
  return 0;
}
fn opaqueAt(v: vec3i, lv: i32) -> bool { let m = matterAt(v, lv); return m != 0 && m != 10; }
// (O.8) The cell of texel t is filled by a static object's matter (the fine grid's texture only holds such marks); a value read there
// as a torch's, the marks left out.
fn solidAt(t: vec3i) -> bool { let e = textureLoad(emit, t, 0).r; return e > 0.0 && e < 0.1; }
fn torchOf(e: f32) -> f32 { return select(e, 0.0, e < 0.1); }
// A cell of the grid full: its centre at its level for the fine grid; for a coarse one, 4 of 8 points at a level 2 finer (the
// majority of 1,28 m let the light through floors and roofs thinner than 64 cm).
fn cellFull(c: vec3i) -> bool {
  let size = G.wrap.w; let k = G.lo.w;
  if (size <= 16) { return opaqueAt(c * size + vec3i(size / 2), k); }
  var n = 0;
  for (var i = 0; i < 8; i++) { if (opaqueAt(c * size + (vec3i(i & 1, (i >> 1) & 1, i >> 2) * 2 + 1) * (size / 4), k - 2)) { n++; } }
  return n >= 4;
}
@compute @workgroup_size(8, 8) fn column(@builtin(global_invocation_id) id: vec3u) {
  let dims = G.dims.xyz;
  if (i32(id.x) >= dims.x || i32(id.y) >= dims.z) { return; }
  let base = G.lo.xyz; let wrap = G.wrap.xyz; let prev = G.prev.xyz; let size = G.wrap.w;
  let tx = i32(id.x); let tz = i32(id.y);
  let cx = base.x + gridMod(vec3i(tx - wrap.x - base.x), vec3i(dims.x)).x; let cz = base.z + gridMod(vec3i(tz - wrap.z - base.z), vec3i(dims.z)).x;
  let fresh = G.prev.w == 0 || cx < prev.x || cx >= prev.x + dims.x || cz < prev.z || cz >= prev.z + dims.z;
  let top = base.y + dims.y - 1;
  // (the column above the window: walked up in cells of G.decay.z voxels at level G.decay.w to the air above the tree)
  var open = above[tx + dims.x * tz];
  if (fresh || G.dims.w != 0 || prev.y != base.y) {
    open = 1.0; let step = i32(G.decay.z);
    for (var k = 1; k < 128; k++) { if (opaqueAt(vec3i(cx * size + size / 2, (top + 1) * size + k * step, cz * size + size / 2), i32(G.decay.w))) { open = 0.0; break; } }
    above[tx + dims.x * tz] = open;
  }
  // (the bounce's seeds: a full cell under an open one with some sky (in a closed cave the sun reaches nothing), its top face in the
  // sun's maps' light: the colour of its matter times the sun's on it, into the bounce's cell of the open one)
  var openAbove = false; var skyAbove = 0.0; let half = dims / 2;
  for (var i = 0; i < dims.y; i++) {
    let cy = top - i; let t = vec3i(tx, gridMod(vec3i(cy + wrap.y), vec3i(dims.y)).x, tz);
    var old = textureLoad(gridSrc, t, 0);
    let entering = fresh || cy < prev.y || cy >= prev.y + dims.y;
    // (the fine grid's opacity read again every frame: an edit near the eye at once; the coarse one's, 8 points a cell, one frame
    // in 4 and for its new cells)
    let full = select(old.a >= 0.5, cellFull(vec3i(cx, cy, cz)), size <= 16 || G.dims.w != 0 || entering) || (size <= 16 && solidAt(t));
    // (new to the window: the fine grid's cells start from the coarse grid's light there (started dark, the cells under a tree's
    // crown, out of the sky's straight way, stayed dark for frames: black flashes walking), the coarse grid's from dark)
    if (entering) {
      old = vec4f(0.0);
      if (size <= 16 && P.coarseLo.w > 0.0) {
        let q = vec3f(vec3i(cx, cy, cz) * size + size / 2) / P.coarseInfo.w; let rel = q - P.coarseLo.xyz;
        if (all(rel > vec3f(0.0)) && all(rel < P.coarseInfo.xyz)) { let g = textureSampleLevel(coarseGrid, skySampler, (q + P.coarseWrap.xyz) / P.coarseInfo.xyz, 0.0); old = vec4f(g.r, g.g, 0.0, 0.0); }
      }
    }
    textureStore(gridDst, t, vec4f(old.r, old.g, select(old.b, 0.0, full), select(0.0, 1.0, full)));
    if (full && openAbove && skyAbove > 0.0 && G.bounce.x > 0.0 && P.sunDir.y > 0.0) {
      let face = vec3i(cx * size + size / 2, (cy + 1) * size, cz * size + size / 2);
      let m = matterAt(face - vec3i(0, max(size / 4, 1), 0), G.lo.w);
      if (m > 0 && sunMapVis(P.eye.xyz + (vec3f(face) - vec3f(P.treeEye.xyz) - P.treeEyeFrac.xyz) / 100.0, vec3f(0.0, 1.0, 0.0), 0.0) > 0.5) {
        let h = gridMod((vec3i(cx, cy + 1, cz) + wrap) >> vec3u(1u), half);
        atomicMax(&seeds[h.x + half.x * (h.y + half.y * h.z)], pack4x8unorm(vec4f(lookColor(entryLook(m)) * P.sunColor.xyz * P.sunDir.y, 0.0)));
      }
    }
    openAbove = !full; skyAbove = old.r;
  }
}
// The spread, by blocks of 8³ cells in workgroup memory with the cells around them: GRID_ITER rounds within the block per pass
// (light went one cell a pass, 2 a frame: a hole dug in a cave, cells new to the window or a light gone took 25 frames to settle,
// lighter then darker: what is too bright only fades by the decay a round), the cells around fixed at the pass's start.
const GRID_ITER = 8;
var<workgroup> gl: array<vec2f, 1000>;
var<workgroup> gk: array<u32, 1000>;
// What a block and the cells around it are made of (session 66): 1 open cells at the full sky, every ray open, no torch; 2 full cells
// without light; 4 anything else; 8 a column closed above the window's top layer.
var<workgroup> gu: atomic<u32>; var<workgroup> gu_val: u32;
@compute @workgroup_size(8, 8, 4) fn spread(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(local_invocation_id) lid: vec3u) {
  if (li == 0u) { atomicStore(&gu, 0u); }
  workgroupBarrier();
  let dims = G.dims.xyz; let base = G.lo.xyz; let wrap = G.wrap.xyz;
  let b = vec3i(wg) * 8;
  // (cells are contiguous within a block: the window's seam is on a multiple of 8 texels)
  let cb = base + gridMod(b - wrap - base, dims);
  // Load: the block and the cells around it (kind: 1 inside the window, 2 full, 8 a full cell holding a torch: its light its
  // source, passed on to its open neighbours (a torch's cell of 1,28 m counted full, the ground's, lit nothing: half the torches
  // seen from afar gave no light); bits 8 to 15 its rays open to the sky, gridRound).
  var made = 0u;
  for (var i = i32(li); i < 1000; i += 256) {
    let l = vec3i(i % 10, (i / 10) % 10, i / 100); let c = cb + l - vec3i(1);
    var kind = 0u; var v = vec4f(0.0);
    if (all(c >= base) && all(c < base + dims)) {
      let tc = gridMod(c + wrap, dims);
      v = textureLoad(gridSrc, tc, 0);
      kind = 1u | select(0u, 2u, v.a >= 0.5) | (u32(round(v.b * 255.0)) << 8u);
      if (v.a >= 0.5) { let e = torchOf(textureLoad(emit, tc, 0).r); if (e > 0.0) { kind |= 8u; v.y = e; } }
      made |= select(select(4u, 2u, v.a >= 0.5 && v.x == 0.0 && v.y == 0.0), 1u, v.a < 0.5 && v.x == 1.0 && v.y == 0.0 && v.z == 1.0);
    }
    gl[i] = v.xy; gk[i] = kind;
  }
  // (the torches' sources at this invocation's two cells, the column above them at the window's top layer)
  let l0 = vec3i(lid) + vec3i(1); let i0 = l0.x + 10 * (l0.y + 10 * l0.z); let i1 = i0 + 400;
  let topLayer = cb.y + i32(lid.y) == base.y + dims.y - 1; let col = b.x + i32(lid.x) + dims.x * (b.z + i32(lid.z));
  let t0 = select(-1.0, above[col], topLayer); let t1 = select(-1.0, above[col + 4 * dims.x], topLayer);
  let s0 = torchOf(textureLoad(emit, b + vec3i(lid), 0).r); let s1 = torchOf(textureLoad(emit, b + vec3i(lid) + vec3i(0, 0, 4), 0).r);
  if (s0 > 0.0 || s1 > 0.0) { made |= 4u; }
  if (topLayer && (t0 < 1.0 || t1 < 1.0)) { made |= 8u; }
  atomicOr(&gu, made);
  // A block of open sky, or of matter no light reaches, with cells around it of the same: its fixed point, written as it is (G.bounce.y,
  // options.lightGridSkip: four blocks in five outdoors; their rays and rounds were most of a pass).
  workgroupBarrier(); if (li == 0u) { gu_val = atomicLoad(&gu); } let whole = workgroupUniformLoad(&gu_val);
  if (G.bounce.y > 0.0 && (whole == 1u || whole == 2u)) {
    let same = select(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(1.0, 0.0, 1.0, 0.0), whole == 1u);
    textureStore(gridDst, b + vec3i(lid), same); textureStore(gridDst, b + vec3i(lid) + vec3i(0, 0, 4), same);
    return;
  }
  // Rays (gridRays), once a pass: the block's layers top to bottom, each from the one above it (the cells around the block's
  // from the last pass), the window's top layer from the column above it (open to the air or not: the columns pass's walk).
  // (recomputed in every round, they made a pass of the fine grid cost 1 to 1,8 ms)
  for (var y = 7; y >= 0; y--) {
    if (i32(lid.y) == y) { gk[i0] = (gk[i0] & 255u) | (gridRays(i0, t0) << 8u); gk[i1] = (gk[i1] & 255u) | (gridRays(i1, t1) << 8u); }
    workgroupBarrier();
  }
  // Rounds: each open cell of the block from its rays and neighbours (gridRound), its torch's source at least.
  let r0 = gridSky(gk[i0] >> 8u); let r1 = gridSky(gk[i1] >> 8u); let q = exp(-2.0 * G.decay.x); let f = exp(-3.6 * G.decay.x);
  for (var r = 0; r < GRID_ITER; r++) {
    let n0 = gridRound(i0, s0, r0, t0, q, f); let n1 = gridRound(i1, s1, r1, t1, q, f);
    workgroupBarrier();
    gl[i0] = n0; gl[i1] = n1;
    workgroupBarrier();
  }
  // Out: an open cell its light, a full one the brightest light of its open neighbours (read filtered by the view: no dark
  // blotches along surfaces).
  gridOut(i0, s0, b + vec3i(lid));
  gridOut(i1, s1, b + vec3i(lid) + vec3i(0, 0, 4));
}
fn gridNext(i: i32, k: i32) -> i32 { return i + select(select(select(select(select(100, -100, k == 4), 10, k == 3), -10, k == 2), 1, k == 1), -1, k == 0); }
// The offset in workgroup memory of a ray's next cell, a layer up and a cell aside (d: 4 along the axes at 45°, 4 along the diagonals).
fn gridRay(d: u32) -> i32 { return 10 + select(select(select(select(select(select(select(-101, -99, d == 6u), 99, d == 5u), 101, d == 4u), -100, d == 3u), 100, d == 2u), -1, d == 1u), 1, d == 0u); }
// The rays of an open cell toward the sky (a mask): 8 rays up, each open if its next cell is open with that ray open (out of the
// window's side: the cell straight above's, the ray goes on straight up). top: the column above the window for its top layer (1
// open, 0 not), -1 below it.
fn gridRays(i: i32, top: f32) -> u32 {
  if ((gk[i] & 2u) != 0u) { return 0u; }
  if (top >= 0.0) { return select(0u, 255u, top > 0.5); }
  let uk = gk[i + 10]; var mask = 0u;
  for (var d = 0u; d < 8u; d++) {
    let nk = gk[i + gridRay(d)]; let rk = select(uk, nk, nk != 0u);
    if ((rk & 3u) == 1u && ((rk >> (8u + d)) & 1u) != 0u) { mask |= 1u << d; }
  }
  return mask;
}
// The sky its open rays give, weighted by their cosines.
fn gridSky(mask: u32) -> f32 { return (0.7071 * f32(countOneBits(mask & 15u)) + 0.5774 * f32(countOneBits(mask & 240u))) / 5.1380; }
// The light of an open cell (x the sky, y its torches): at least its rays' sky, the sky of the open cell straight above times q
// (down a shaft: 4 % a fine cell once its rays are cut off, a gradient over metres) or of an open cell beside or below times f
// (into a tunnel: 7 % a fine cell). (the sky whole down any open column, less a constant sideways: a well as bright at 10 m as
// at its mouth, the same grey everywhere, then black at once a few metres into a tunnel off it)
fn gridRound(i: i32, src: f32, rays: f32, top: f32, q: f32, f: f32) -> vec2f {
  if ((gk[i] & 2u) != 0u) { return gl[i]; }
  var vertical = top;
  if (top < 0.0) { vertical = select(0.0, gl[i + 10].x, (gk[i + 10] & 3u) == 1u); }
  var v = vec2f(max(rays, vertical * q), src);
  for (var k = 0; k < 6; k++) {
    let n = gridNext(i, k); let nk = gk[n];
    if ((nk & 3u) == 1u) { v = max(v, vec2f(gl[n].x * f, gl[n].y - G.decay.y)); } else if ((nk & 8u) != 0u) { v.y = max(v.y, gl[n].y - G.decay.y); }
  }
  return v;
}
fn gridOut(i: i32, src: f32, t: vec3i) {
  let kind = gk[i];
  if ((kind & 2u) == 0u) { textureStore(gridDst, t, vec4f(max(gl[i], vec2f(0.0)), f32(kind >> 8u) / 255.0, 0.0)); return; }
  var show = vec2f(0.0, src);
  for (var k = 0; k < 6; k++) { let n = gridNext(i, k); if ((gk[n] & 3u) == 1u) { show = max(show, gl[n]); } }
  textureStore(gridDst, t, vec4f(show, 0.0, 1.0));
}