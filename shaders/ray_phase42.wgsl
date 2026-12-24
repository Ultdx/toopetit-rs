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
// (O.1) The objects a ray meets: 0 all of them, 1 only the bodies out of the sun's maps, -1 all but them.
var<private> bodyRays: i32 = 0;
// Whether the image has characters drawn by a skin (skins.rs): without any, none of what is theirs is in the pass (`lab`: 0.06 ms of 4.3).
override SKINS: bool = true;
// Whether a look or the scene asks for what is seen close (close_up.rs: wear, grain, cut, translucency, a wet shore): a scene without is compiled without.
override MATTERS: bool = true;
// Whether this ray passes the rigid stand-ins of the sheets of cloth (skins.rs): those to the sky and to the lamps, which know nothing of how it hangs.
var<private> pastSheets: bool = false;
var<private> rayBias: f32 = 0.0;
var<private> objT0: f32 = 0.0;
var<private> leafAxis: i32 = -1;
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
  if (id == TREE_ID && regionTable >= 0) { return objectSlots[regionTable + m]; }
  return entryLook(m);
}
// The terrain's regions (docs/architecture/palette.md, step 2): the first word of the table of the region where the terrain is met, -1 for none.
// Their map is in the objects' slots, its head at the word P.looksOn.y - 2 (1: no region): a cell's size, where the map starts from the eye, its
// cells along x and z, how many regions, then each region's table, then a byte a cell. A border is a cell wide, grained by half metres.
var<private> regionTable: i32 = -1;
fn regionOf(p: vec3f) -> i32 {
  if (P.looksOn.y < 1.5) { return -1; }
  let h = i32(P.looksOn.y) - 2;
  let cell = bitcast<f32>(objectSlots[h]); let n = vec2i(objectSlots[h + 3], objectSlots[h + 4]);
  let d = (p.xz - P.eye.xz - vec2f(bitcast<f32>(objectSlots[h + 1]), bitcast<f32>(objectSlots[h + 2]))) / cell;
  let g = floor(d * cell * 2.0);
  let c = vec2i(floor(d + vec2f(hash3(vec3f(g, 1.0)), hash3(vec3f(g, 2.0))) - 0.5));
  if (any(c < vec2i(0)) || any(c >= n)) { return -1; }
  let k = c.x + c.y * n.x;
  let r = (bitcast<u32>(objectSlots[h + 8 + objectSlots[h + 5] + (k >> 2u)]) >> (8u * u32(k & 3))) & 255u;
  if (r == 0u) { return -1; }
  return objectSlots[h + 7 + i32(r)];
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
  // (a ray that goes on behind a leaf the wind hides: the face it left that cell by, as the walk would have it)
  if (!objects && leafAxis >= 0) { normal = select(select(vec3f(0.0, 0.0, -sign(rd.z)), vec3f(0.0, -sign(rd.y), 0.0), leafAxis == 1), vec3f(-sign(rd.x), 0.0, 0.0), leafAxis == 0); }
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
    // (O.1: a body out of the sun's maps has a fraction in its texel 9.w; this ray wants only them, or none of them)
    // (0.05 of it: a part of a character whose skin casts its shadow (P.grids.y: those there are, a bit each), no sun's ray meets it; 0.03: its cape)
    if (bodyRays != 0 || (SKINS && (anyHit || pastSheets) && P.grids.y > 0.0)) {
      let out = fract(obj(9, id).w);
      if ((bodyRays != 0 && (out > 0.1) != (bodyRays > 0)) || (SKINS && out > 0.01 && ((anyHit && out < 0.1) || (pastSheets && out < 0.04)))) { continue; }
    }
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
struct Layers { head: array<vec4u, 64>, v: array<vec4f, 4000> };
@group(1) @binding(4) var<uniform> LY: Layers;
// The layers of look l: where the first is (a row of LY.v, or for a look past 256 a word of objectSlots), how many.
fn lyHead(l: i32) -> vec2i {
  if (l < 256) { let hd = LY.head[l >> 2][l & 3]; return vec2i(i32(hd & 0xffffu) * 10, i32(hd >> 16u)); }
  let w = 20 * (l - 256) + 16; return vec2i(objectSlots[w], objectSlots[w + 1]);
}
struct LyRows { a: vec4f, b: vec4f, c: vec4f, d: vec4f, e: vec4f, f: vec4f, g: vec4f, h: vec4f, i: vec4f, j: vec4f };
fn lyRows(l: i32, start: i32, k: i32) -> LyRows {
  if (l < 256) { let o = start + k * 10; return LyRows(LY.v[o], LY.v[o + 1], LY.v[o + 2], LY.v[o + 3], LY.v[o + 4], LY.v[o + 5], LY.v[o + 6], LY.v[o + 7], LY.v[o + 8], LY.v[o + 9]); }
  let w = start + k * 40; return LyRows(ownRow(w), ownRow(w + 4), ownRow(w + 8), ownRow(w + 12), ownRow(w + 16), ownRow(w + 20), ownRow(w + 24), ownRow(w + 28), ownRow(w + 32), ownRow(w + 36));
}
fn lyCorner(i: vec3i, s: i32) -> f32 { return f32(pcg3(i + vec3i(s * 7919, s * 104729, s * 1299709)) >> 8u) / 16777216.0; }
// (its value and its gradient along x, y, z: Quilez's analytic derivatives of the quintic interpolation; computed for the layers in relief
// only, nothing measurable was saved, 23/11)
// The hashes of the four corners of a cell's face (pcg3 of each, its products by place shared: h its first product, at the cell and at the next one).
struct LyCorners { a: vec4u, b: vec4u };
fn lyHash4(x: vec4u, y: vec4u, z: u32) -> vec4u {
  var a = x + y * z; var b = y + z * a; var c = z + a * b;
  a ^= a >> vec4u(16u); b ^= b >> vec4u(16u); c ^= c >> vec4u(16u);
  return a + b * c;
}
fn lyCorners(i: vec3i, s: i32) -> LyCorners {
  let h = bitcast<vec3u>(i + vec3i(s * 7919, s * 104729, s * 1299709)) * 1664525u + 1013904223u; let k = h + 1664525u;
  let x = vec4u(h.x, k.x, h.x, k.x); let y = vec4u(h.y, h.y, k.y, k.y);
  return LyCorners(lyHash4(x, y, h.z), lyHash4(x, y, k.z));
}
// (the sum of a cell's eight corners, a the four at its low z, b the four at its high one, by the weights u: its value, its slopes along u)
fn lyBlend(a: vec4f, b: vec4f, u: vec3f) -> vec4f {
  let m = mix(a, b, u.z); let d = b - a;
  return vec4f(mix(mix(m.x, m.y, u.x), mix(m.z, m.w, u.x), u.y), mix(m.y - m.x, m.w - m.z, u.y), mix(m.z - m.x, m.w - m.y, u.x), mix(mix(d.x, d.y, u.x), mix(d.z, d.w, u.x), u.y));
}
fn lyValue(p: vec3f, s: i32) -> vec4f {
  let f = fract(p); let h = lyCorners(vec3i(floor(p)), s);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  // (a hash's 23 high bits as a number from 1 to 2: a conversion costs four of the other steps)
  let v = lyBlend(bitcast<vec4f>((h.a >> vec4u(9u)) | vec4u(0x3f800000u)), bitcast<vec4f>((h.b >> vec4u(9u)) | vec4u(0x3f800000u)), u);
  return vec4f(2.0 * v.x - 3.0, 2.0 * du * v.yzw);
}
// (a ramp from a to b, decreasing when a > b, smoothed: a mask's part)
fn lyRamp(a: f32, b: f32, x: f32) -> f32 { let u = clamp((x - a) / (b - a), 0.0, 1.0); return u * u * (3.0 - 2.0 * u); }
// (octave o of period per / 2^o fades from 3 pixels' footprint to one: what would flicker under the TAA is gone, its weight kept; its
// gradient per unit of p with it. Phase 42.1: an octave faded out, and every finer one, not computed: the same sum, the weights' total in
// closed form, exact)
fn lyFbm(p: vec3f, s: i32, n: i32, foot: f32, per: f32, ridged: bool) -> vec4f {
  var r = vec4f(0.0); var q = p; var w = 0.5; let tot = 1.0 - 1.0 / f32(1u << u32(n)); var pe = per; var fr = 1.0;
  for (var o = 0; o < 4; o++) {
    if (o >= n) { break; }
    let k = w * (1.0 - smoothstep(0.33 * pe, pe, 3.0 * foot));
    if (k <= 0.0) { break; }
    var v = lyValue(q, s + o); if (ridged) { v = vec4f(1.0 - 2.0 * abs(v.x), -2.0 * sign(v.x) * v.yzw); }
    r += vec4f(v.x * k, v.yzw * k * fr);
    q *= 2.0; w *= 0.5; pe *= 0.5; fr *= 2.0;
  }
  return r / tot;
}
// (phase 42.1) A gradient noise and its gradient (Perlin's, the analytic derivatives of the quintic interpolation), times 2: the value
// noise's spread; a corner's gradient from one hash (three fields of ten bits, -1 to 1).
// (ten bits of a hash as a number from -1 to 1, its exponent set by hand)
fn lyTen(h: vec4u) -> vec4f { return bitcast<vec4f>((h & vec4u(0x7fe000u)) | vec4u(0x40000000u)) - 2.9990234; }
fn lyGradient(p: vec3f, s: i32) -> vec4f {
  let w = fract(p); let h = lyCorners(vec3i(floor(p)), s);
  let u = w * w * w * (w * (w * 6.0 - 15.0) + 10.0); let du = 30.0 * w * w * (w * (w - 2.0) + 1.0);
  let ax = lyTen(h.a << vec4u(13u)); let ay = lyTen(h.a << vec4u(3u)); let az = lyTen(h.a >> vec4u(7u));
  let bx = lyTen(h.b << vec4u(13u)); let by = lyTen(h.b << vec4u(3u)); let bz = lyTen(h.b >> vec4u(7u));
  let wx = vec4f(w.x, w.x - 1.0, w.x, w.x - 1.0); let wy = vec4f(w.y, w.y, w.y - 1.0, w.y - 1.0);
  let v = lyBlend(ax * wx + ay * wy + az * w.z, bx * wx + by * wy + bz * (w.z - 1.0), u);
  // (the corners' gradients by their weights)
  let k = vec4f(1.0 - u.x, u.x, 1.0 - u.x, u.x) * vec4f(1.0 - u.y, 1.0 - u.y, u.y, u.y); let ka = k * (1.0 - u.z); let kb = k * u.z;
  let g = vec3f(dot(ka, ax) + dot(kb, bx), dot(ka, ay) + dot(kb, by), dot(ka, az) + dot(kb, bz));
  return 2.0 * vec4f(v.x, g + du * v.yzw);
}
// (its fractal sum: each octave turned by a fixed rotation (orthonormal) and doubled, no octave along another's axes, faded under the pixel
// as lyFbm; its gradient per unit of p back through the rotations, the transpose of their product)
fn lyFbmGradient(p: vec3f, s: i32, n: i32, foot: f32, per: f32, ridged: bool) -> vec4f {
  let turn = mat3x3f(0.0, 0.8, 0.6, -0.8, 0.36, -0.48, -0.6, -0.48, 0.64);
  var r = vec4f(0.0); var q = p; var w = 0.5; let tot = 1.0 - 1.0 / f32(1u << u32(n)); var pe = per; var back = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  for (var o = 0; o < 4; o++) {
    if (o >= n) { break; }
    let k = w * (1.0 - smoothstep(0.33 * pe, pe, 3.0 * foot));
    if (k <= 0.0) { break; }
    var v = lyGradient(q, s + o); if (ridged) { v = vec4f(1.0 - 2.0 * abs(v.x), -2.0 * sign(v.x) * v.yzw); }
    r += vec4f(v.x * k, (back * v.yzw) * k);
    q = 2.0 * (turn * q); back = 2.0 * (back * transpose(turn)); w *= 0.5; pe *= 0.5;
  }
  return r / tot;
}
// (a cellular noise in the plane of the face, 2D: its nearest point among 3 × 3, then the distance to its cell's edge among the 5 × 5 around
// that point (the exact distance to the bisectors, Quilez) and the direction across that edge (its gradient is minus it: the joint's relief).
// In 3D, cut by a face, two cells one over the other met it along a bisector almost parallel to it: their joint was a wide dark wedge across
// the cells, Yohan's gradients on the castle's floor, 23/11; 3 × 3 for the edge left joints cut off)
struct LyCell { id: f32, edge: f32, across: vec2f };
fn lyPoint(g: vec2i, s: i32) -> vec3f { let hs = pcg3(vec3i(g, s * 7919)); return vec3f(f32(hs & 1023u) / 1023.0, f32((hs >> 10u) & 1023u) / 1023.0, f32(hs >> 8u) / 16777216.0); }
fn lyCells(p: vec2f, s: i32) -> LyCell {
  let i = vec2i(floor(p)); let f = fract(p);
  var best = 64.0; var mg = vec2i(0); var mr = vec2f(0.0); var id = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2i(x, y); let k = lyPoint(i + g, s); let rr = vec2f(g) + k.xy - f; let d2 = dot(rr, rr);
    if (d2 < best) { best = d2; mg = g; mr = rr; id = k.z; }
  } }
  var edge = 8.0; var across = vec2f(0.0);
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let g = mg + vec2i(x, y); let rr = vec2f(g) + lyPoint(i + g, s).xy - f; let dd = rr - mr;
    if (dot(dd, dd) > 1e-5) { let nd = normalize(dd); let e = dot(0.5 * (mr + rr), nd); if (e < edge) { edge = e; across = nd; } }
  } }
  return LyCell(id, edge, across);
}
// Leaves in the wind (phase 32.8): a cell of a matter that sways shows only if the cells the wind brings onto it and takes it from do not both hold air
// (thin along its way: the edges of fronds come and go; on the face of a bush, whole patches came and went), where a cell is finer than the wind's
// reach, for the eye's rays: the light's keep the still shape. Read at the cell a ray met in the terrain's tree, out of its walk (in the walk, the
// mere presence of this cost the pass 0.4 ms of 9): the metres along the ray at which it leaves a cell that does not show and the axis of the face
// it leaves it by (the ray goes on from there, as the walk did from an empty cell), else -1.
fn leafGone(h: Hit, ro: vec3f, rd: vec3f) -> vec2f {
  let none = vec2f(-1.0);
  let k = u32(hitLevel(h));
  if (h.id != TREE_ID || k >= 2u || hitBrick(h) <= 0) { return none; }
  let sw = P.looks[4 * entryLook(h.material) + 3].w * min(length(P.wind.xy) * 0.4, 4.0);
  if (sw <= 0.0) { return none; }
  let cv = h.voxel >> vec3u(k); let c = cv & vec3i(15); let lo = cv << vec3u(k); let size = f32(1u << k);
  let at = vec3f(lo) * 0.01; let beat = P.windPhase.x * 6.0 + P.windPhase.y * 11.0;
  let bend = normalize(vec3f(P.wind.x, 0.0, P.wind.y) + vec3f(1e-4)) * (0.5 + 0.5 * sin(at.x * 1.7 + at.z * 1.3 + beat)) + 0.5 * vec3f(sin(at.y * 5.0 + P.windPhase.x * 13.0 + P.windPhase.y * 23.0), 0.0, sin(at.z * 5.1 + P.windPhase.x * 14.0 + P.windPhase.y * 25.0));
  let moved = vec3i(round(bend * sw / size));
  let there = c + moved; let back = c - moved;
  if (all(moved == vec3i(0)) || any(there < vec3i(0)) || any(there >= vec3i(16)) || any(back < vec3i(0)) || any(back >= vec3i(16))) { return none; }
  let info = brickInfo(hitBrick(h));
  if (cellIn(info, there) != 0 || cellIn(info, back) != 0) { return none; }
  // (the cell's box from the ray's origin, in voxels: whole numbers from the eye's cell, as the walk)
  let o = (ro - P.eye.xyz) * 100.0 + P.treeEyeFrac.xyz - vec3f(lo - P.treeEye.xyz);
  let ts = (step(vec3f(0.0), rd) * size - o) / select(min(rd, vec3f(-1e-9)), max(rd, vec3f(1e-9)), rd >= vec3f(0.0));
  return vec2f((min(ts.x, min(ts.y, ts.z)) + h.t * 2e-4) * 0.01, select(select(2.0, 1.0, ts.y <= ts.z), 0.0, ts.x <= ts.y && ts.x <= ts.z));
}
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
// The sun at a point under the weather (session 94): y the share of its beam that reaches it (the water's glint), x the share of its light the ground takes
// there. What hides it: the clouds' field along the beam's slant (cloudCover is the cover straight up; through a layer the way is 1 / the sun's height longer, at
// most 4 times: the grid's read is rough for a low sun), a front's deck (the sky drawn has no gap there: clouds.ts, density), the rain or snow on its way down
// from the clouds' bottom at the curtains' density (clouds.ts, curtains: kilometres of a downpour). Under the clouds the ground keeps a share of it, 1 - P.clouds.w
// (the eye's overcast), under a deck or a downpour as under an overcast eye (0.95): seen from outside, the ground under a storm kept 30 % of the sun. Under
// a storm the sea mirrored a sun its sky hid, and the ground had patches of sun under a closed sky.
fn cloudSun(p: vec3f) -> vec2f {
  let l = P.sunDir.xyz; let up = max(l.y, 0.02);
  let w = cloudFront(p.xz + l.xz / (up + 0.08) * (P.cloudShape.x - p.y));
  let deck = smoothstep(0.01, 0.2, w) * smoothstep(0.7, 1.0, P.frontTo.x);
  let amount = max(mix(P.precipSky.x, P.frontTo.z, w), mix(P.precipSky.y, P.frontTo.w, w));
  let rain = exp(-select(0.0, pow(amount, 2.2) * P.precipSky.z * max(P.cloudShape.x - p.y, 0.0) / up, amount > 0.0));
  let beam = pow(1.0 - cloudCover(p), 1.0 / max(up, 0.25)) * (1.0 - deck) * rain;
  let kept = mix(P.clouds.w, max(P.clouds.w, 0.95), max(deck, 1.0 - rain));
  return vec2f(1.0 - kept * (1.0 - beam), beam);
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
// (its radiance times this; n·l in it, and P.looksOn.x: π where a light's colour is what a matt ground sends back of it, 1 a third of that), and the sky's by the split sum (Karis' fit of the environment's BRDF).
fn ggx(n: vec3f, v: vec3f, l: vec3f, r: f32, f0: vec3f) -> vec3f {
  let nl = dot(n, l);
  if (nl <= 0.0) { return vec3f(0.0); }
  let hv = normalize(v + l); let nv = max(dot(n, v), 1e-3); let nh = max(dot(n, hv), 0.0); let vh = max(dot(v, hv), 0.0);
  let a = max(r * r, 0.002); let a2 = a * a; let d = nh * nh * (a2 - 1.0) + 1.0; let k = (r + 1.0) * (r + 1.0) * 0.125;
  let g = nl / (nl * (1.0 - k) + k) / (nv * (1.0 - k) + k);
  return (f0 + (1.0 - f0) * pow(1.0 - vh, 5.0)) * (a2 / (3.14159265 * d * d) * g * 0.25 * P.looksOn.x);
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
  regionTable = -1;
  if (h.id == TREE_ID) { regionTable = regionOf(point); }
  let look = lookAt(h.material, h.id);
  // (an emitter shows its light: the lamp's look, and any look given an emission, phase 20.2)
  let glow = lookPart(look, 3).xyz;
  if (look == 13 || (P.looksOn.z > 0.0 && any(glow > vec3f(0.0)))) { return glow * max(lookPart(look, 1).w, 1.0); }
  var base = lookColor(look); let surfHas = surfOn && (surfIn.y & 1u) != 0u; if (surfHas) { base = surfAlbedo(); }
  // Match far coarse voxel canopy albedo to near frond crowns' inner self-shadowing so distant forests blend cleanly.
  if (h.id == TREE_ID && (crownRow(h.material) & 65536u) != 0u && hitLevel(h) >= 4 && hitLevel(h) < 8) {
    base *= mix(1.0, 0.86, smoothstep(3.0, 7.0, f32(hitLevel(h))));
  }
  base *= 0.965 + 0.07 * hash3(floor(h.local / h.cell));
  var lyRough = 0.0; var lyBump = vec3f(0.0); var lyAo = 1.0;
  if (!surfHas) {
    // (the point touched itself, never its cell's centre (h.local: a joint in steps of a centimetre); an object's in its frame, from its
    // eye's voxel and fraction as the objects' normals read it)
    let oi = max(h.id, 0); let rq = obj(2, oi); let back = vec4f(-rq.xyz, rq.w);
    let at = select((rotateQ(point - P.eye.xyz, back) * 100.0 + obj(7, oi).xyz + obj(4, oi).xyz) * 0.01, point, h.id == TREE_ID);
    let foot = h.t * 2.0 * P.fov / P.resolution.y; let nl = select(rotateQ(h.n, back), h.n, h.id == TREE_ID);
    let up = select(obj(1, oi).y * 0.01 - at.y, at.y, h.id == TREE_ID);
    let hd = lyHead(look); let start = hd.x; let count = hd.y;
    var t0 = 0.5; var t1 = 0.5; var grad = vec3f(0.0);
    for (var j = 0; j < 3; j++) {
      if (j >= count) { break; }
      let ly = lyRows(look, start, j); let a = ly.a; let b = ly.b; let c = ly.c; let d = ly.d; let e = ly.e; let mf = ly.f; let mg = ly.g; let mh = ly.h; let lw = ly.i; let lx = ly.j;
      let kind = i32(a.x + 0.5); let seed = i32(c.w + 0.5); let flags = u32(e.w + 0.5);
      // (its mask first: a layer that does not show here costs no noise)
      var m = 1.0;
      if ((flags & 1u) != 0u) { m *= lyRamp(mf.x, mf.y, dot(nl, e.xyz)); }
      if ((flags & 2u) != 0u) { m *= lyRamp(mf.z, mf.w, skyVis); }
      if ((flags & 4u) != 0u) { m *= lyRamp(mg.x, mg.y, select(at.y, up, mg.z > 0.5)); }
      if ((flags & 8u) != 0u) { m *= lyRamp(mg.w, mh.x, h.t); }
      if ((flags & 16u) != 0u) { m *= lyRamp(mh.z, mh.w, select(t0, t1, mh.y > 0.5)); }
      if (MATTERS) { if ((flags & 32u) != 0u) { m *= closeMask(lx.w); } }
      var q = at * a.yzw; let fade = 1.0 - smoothstep(0.33 * d.z, d.z, 3.0 * foot);
      if (c.y > 0.0 && m > 0.0 && fade > 0.0) { let wq = q * 0.5; q += c.y * a.yzw * vec3f(lyValue(wq, seed + 11).x, lyValue(wq + 17.0, seed + 12).x, lyValue(wq + 31.0, seed + 13).x); }
      var t = 0.5; var g = vec3f(0.0); var joint = 0.0;
      if (m > 0.0 && fade > 0.0) {
        if (kind == 1) { let v = lyFbm(q, seed, i32(c.x + 0.5), foot, d.z, false); t = 0.5 + 0.5 * v.x; g = 0.5 * v.yzw; }
        if (kind == 3) { let v = lyFbm(q, seed + 5, i32(c.x + 0.5), foot, d.z, true); t = 0.5 + 0.5 * v.x; g = 0.5 * v.yzw; }
        if (kind >= 4) { let v = lyFbmGradient(q, seed + select(0, 5, kind == 5), i32(c.x + 0.5), foot, d.z, kind == 5); t = clamp(0.5 + 0.5 * v.x, 0.0, 1.0); g = 0.5 * v.yzw; }
        if (kind == 2) {
          // (the face's plane: the dominant axis of the normal; its 2D gradient back on its two axes)
          let n = abs(nl); let onX = n.x > n.y && n.x > n.z; let onZ = !onX && n.z > n.y;
          var cp = select(select(q.xz, q.xy, onZ), q.zy, onX);
          // (phase 42.1: one value noise three times finer than a cell: its gradient moves the plane (its edges no straight lines), its value
          // changes the joint's width along it)
          var ev = vec4f(0.0); if (lx.y > 0.0 || lx.z > 0.0) { ev = lyValue(vec3f(cp * 3.0, 0.0), seed + 21); }
          cp += lx.y * 0.3 * ev.yz;
          let jw = d.x * max(0.0, 1.0 + lx.z * ev.x);
          let cl = lyCells(cp, seed); t = mix(0.5, cl.id, fade);
          if (d.x > 0.0) {
            // (a joint 1 at the edge, 0 from d.x on; its relief a groove one joint wider, the cell's edge rounded into it where the joint
            // does not darken it: the height −bevel, its gradient −dB/dedge × −across)
            let u = clamp((cl.edge - 0.5 * jw) / (0.5 * jw), 0.0, 1.0); joint = (1.0 - u * u * (3.0 - 2.0 * u)) * fade;
            let ub = clamp((cl.edge - 0.5 * jw) / (1.5 * jw), 0.0, 1.0);
            let s2 = -6.0 * ub * (1.0 - ub) / (1.5 * jw) * fade * cl.across;
            g = select(select(vec3f(s2.x, 0.0, s2.y), vec3f(s2.x, s2.y, 0.0), onZ), vec3f(0.0, s2.y, s2.x), onX);
          }
        }
      }
      base = mix(base, b.rgb, clamp(b.w * (2.0 * t - 1.0), 0.0, 1.0) * m);
      // (phase 42.1: the low colour where the field is low; the hollows, a cell's joint or the field's low part, hiding the sky)
      if (lw.w > 0.0) { base = mix(base, lw.rgb, clamp(lw.w * (1.0 - 2.0 * t), 0.0, 1.0) * m); }
      if (lx.x > 0.0) { let hl = clamp(1.0 - 2.0 * t, 0.0, 1.0); lyAo *= 1.0 - lx.x * select(hl * hl, joint, kind == 2) * m; }
      base *= 1.0 - d.y * joint * m;
      lyRough += c.z * (2.0 * t - 1.0) * m;
      grad += d.w * m * g * a.yzw;
      if (j == 0) { t0 = t; } else { t1 = t; }
    }
    lyBump = select(rotateQ(grad, rq), grad, h.id == TREE_ID);
  }
  if (MATTERS) { if (surfOn) { let c = closeUp(look, base, h, point); base = c.base; lyAo *= c.ao; lyBump += c.grad; } }
  // (a look that varies, phase 32.10: read at the point touched, in metres, the same at every level of detail: plaques, tufts faded as they
  // come under the pixel, cell by cell at 1 cm faded sooner; a moving object's in its own frame, no pattern sliding over it: h.local is
  // already in metres, as the cell; read times 0.01, an object's pattern was 100 times too big, its grain blocks of a metre)
  let vary = lookPart(look, 0).w * P.wet.w;
  if (vary > 0.0) {
    let at = select(h.local, point, h.id == TREE_ID);
    let q = at.xz + at.y * 0.37;
    let wide = sin(q.x * 0.71 + sin(q.y * 0.43) * 1.7) * sin(q.y * 0.59 + sin(q.x * 0.37 + 1.3) * 1.9);
    let foot = h.t * 2.0 * P.fov / P.resolution.y;
    // (each read only where it shows: faded out beyond)
    var tuft = 0.0; var grain = 0.0;
    if (foot < 0.3) { tuft = sin(q.x * 14.3 + sin(q.y * 9.1) * 2.1) * sin(q.y * 12.7 + sin(q.x * 8.3) * 2.3) * (1.0 - smoothstep(0.08, 0.3, foot)); }
    if (foot < 0.03) { grain = (hash3(floor(at * 100.0)) - 0.5) * (1.0 - smoothstep(0.008, 0.03, foot)); }
    base *= 1.0 + vary * (wide * 0.14 + tuft * 0.09 + grain * 0.24);
    // (dry and green plaques: the same brightness, another hue)
    base *= mix(vec3f(1.0), vec3f(1.2, 1.03, 0.7), clamp(wide * 0.6 + tuft * 0.2 + 0.25, 0.0, 1.0) * vary * 0.5);
  }
  if (look == 3) { base *= 0.8 + 0.2 * sin(h.local.x * 70.0 + sin(h.local.z * 15.0)); }
  if (look == 8 && abs(h.n.y) > 0.8 && point.y < 0.1) { let f = abs(fract(point.xz * 2.0) - 0.5); base = vec3f(0.12, 0.16, 0.19) * (1.0 - 0.32 * step(0.483, max(f.x, f.y))); }
  if (P.view == 1) { let b = floor(h.local / (h.cell * 16.0)); base = 0.15 + 0.55 * vec3f(hash3(b), hash3(b + 7.0), hash3(b + 17.0)); }
  if (P.view == 2) { let stress = obj(3, h.id).w; base = mix(vec3f(0.055, 0.5, 0.32), vec3f(0.95, 0.08, 0.02), clamp(stress * 2.0, 0.0, 1.0)); }
  if (P.view == 4 || P.view == 8) { return h.n * 0.5 + 0.5; }
  if (P.view == 3) { let k = select(f32(h.id) + 64.0 * f32(hitLevel(h)), 50.0 + f32(hitLevel(h)), h.id == TREE_ID); base = 0.25 + 0.6 * vec3f(hash3(vec3f(k)), hash3(vec3f(k + 3.0)), hash3(vec3f(k + 9.0))); }
  // (snow on what faces up under the open sky, phase 32.4: its depth against what hides the ground, in patches at first; its look: no cell changes yet)
  if (P.snowCover.x > 0.0 && skyVis > 0.0 && h.n.y > 0.35) {
    let sq = point.xz; let thin = 0.5 + 0.5 * sin(sq.x * 1.7 + sin(sq.y * 1.3) * 2.0) * sin(sq.y * 1.9 + sin(sq.x * 0.9) * 2.0);
    let cover = smoothstep(0.0, 1.0, P.snowCover.x / P.snowCover.y * (0.6 + 0.8 * thin)) * smoothstep(0.35, 0.8, h.n.y) * clamp(skyVis * 1.6, 0.0, 1.0);
    base = mix(base, vec3f(0.82, 0.85, 0.9), cover);
  }
  var contact = 1.0;
  if (P.extra.y > 0.0 && h.n.y > 0.5) { contact = 0.8 + 0.2 * smoothstep(0.0, 0.13, point.y); }
  // Sun (or moon) with its shadow; sky light from above (less on walls and undersides), a tenth of it where the
  // sky is hidden (caves, under overhangs: the light bounced inside; without it a cavity seen from afar was a
  // black stain), plus the least light.
  // (leaves in the wind, phase 32.8: their normal stirred, fast in the gusts, and no cell moved; only a scene that has a wind)
  var lightN = h.n; if (dot(lyBump, lyBump) > 0.0) { let tg = lyBump - h.n * dot(lyBump, h.n); let tl = length(tg); let nb = normalize(h.n - tg * min(1.0, 0.7 / max(tl, 1e-6))); if (dot(nb, -rd) > 0.05) { lightN = nb; } } if (surfHas) { lightN = surfNormal(); }
  let sway = lookPart(look, 3).w * length(P.wind.xy);
  if (sway > 0.0) {
    let q = point * 0.9; let beat = P.windPhase.x * 6.0 + P.windPhase.y * 11.0;
    lightN = normalize(h.n + min(sway * 0.09, 0.45) * vec3f(sin(q.x * 3.1 + q.y * 1.7 + beat), 0.5 * sin(q.y * 2.3 + q.z * 2.9 + P.windPhase.x * 8.0 + P.windPhase.y * 14.0), sin(q.z * 3.7 + q.x * 1.3 - P.windPhase.x * 5.0 - P.windPhase.y * 9.0)));
  }
  let sunlight = P.sunColor.xyz * max(0.0, dot(lightN, P.sunDir.xyz)) * sunVis;
  // (P.image.y of it near, a tenth from 20 to 60 m away: from near, a deep tunnel was never dark; from afar, a cavity
  // without it was a black stain)
  // (with the light grids (ambient 0), still P.coarseWrap.w of it from 20 to 60 m: a cave seen from afar is no black stain)
  let floorLight = max(mix(P.image.y, max(P.image.y, 0.1), smoothstep(20.0, 60.0, h.t)) * ambient, P.coarseWrap.w * smoothstep(20.0, 60.0, h.t));
  let skylight = P.skyLight.xyz * (0.75 + 0.25 * lightN.y) * (floorLight + (1.0 - floorLight) * skyVis) * lyAo * select(1.0, surfAo(), surfHas) + vec3f(P.lighting.x * ambient);
  // Specular (phase 20.2, options.specular): a look polished (roughness under 1) or metallic, its diffuse part less its metal, the
  // sun's highlight in its shadow, the sky in its reflected direction where the sky reaches (blurred toward the sky's light as it
  // roughens), the point lights' highlights.
  var lp = lookPart(look, 1); if (lyRough != 0.0) { lp.x = clamp(lp.x + lyRough, 0.02, 0.999); } if (surfHas) { lp.x = surfRough(); }
  let shiny = P.looksOn.x > 0.0 && (lp.x < 0.999 || lp.y > 0.0);
  var f0 = vec3f(0.04); var spec = vec3f(0.0); let v = -rd;
  if (shiny) {
    f0 = mix(vec3f(0.04), base, lp.y);
    spec = ggx(lightN, v, P.sunDir.xyz, lp.x, f0) * P.sunColor.xyz * sunVis * contact;
    let env = mix(skyColor(reflect(rd, lightN)), P.skyLight.xyz, lp.x * lp.x) * (floorLight + (1.0 - floorLight) * skyVis);
    spec += env * envBrdf(f0, lp.x, max(dot(lightN, v), 1e-3));
    base *= 1.0 - lp.y;
  }
  var result = base * (sunlight + skylight) * contact + spec;
  if (MATTERS) { if (surfOn) { result += base * closeLight(rd, lightN, sunVis); } }
  for (var i = 0; i < 16; i++) {
    if (i >= P.lightCount) { break; }
    let lit = pointLight(i, point, lightN) * select(1.0, lightVis, i == picked) * torchVis(i, point, h.n) * select(1.0, P.skyGridLo.w / 4.0, P.lightColor[i].w > 0.0);
    result += base * lit;
    if (shiny) { let L = normalize(P.lightPos[i].xyz - point); result += lit * ggx(lightN, v, L, lp.x, f0) / max(0.25 + 0.75 * max(0.0, dot(lightN, L)), 0.25); }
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
struct FrameOut { @location(0) color: vec4f, @location(1) light: vec4f };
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
// (O.2: p where the body of bounding sphere m, its centre and radius, can shadow it: not farther up the light than the sphere's top, within
// the shadows' reach behind it, P.moverInfo.y; P.movers[k] is the body of P.sunBoxes[k])
fn bodyBehind(p: vec3f, m: vec4f) -> bool { let s = dot(p - m.xyz, P.sunDir.xyz); return s < m.w && s > -(m.w + P.moverInfo.y); }
// A point in the shadow of an actor or a moving body (P.sunBoxes: the rectangles of their silhouettes seen from the sun, around the eye, as
// the planner's axes), phase 30: the same on every frame, no noise.
fn bodyShade(p: vec3f) -> bool {
  let d = p - P.eye.xyz; let q = vec2f(dot(d, P.sunBoxU.xyz), dot(d, P.sunBoxV.xyz));
  for (var k = 0; k < i32(P.moverInfo.x); k++) { let b = P.sunBoxes[k]; if (all(q >= b.xy) && all(q <= b.zw) && bodyBehind(p, P.movers[k]) && (!SKINS || ((u32(P.grids.y) >> u32(k)) & 1u) == 0u)) { return true; } }
  return false;
}
// The shadow of the characters' skins at point p (normal n): each of those near the eye has a tile of torchMaps (no torch has its cube there while one is),
// the rectangle of its body (P.sunBoxes) as the sun sees it, per texel the height of the first of its surface (skin_shadow.wgsl). As the sun's maps:
// the blockers around, their mean distance the width of the edge, 8 taps of 4 texels over it.
const SKIN_TILE: f32 = 320.0;
fn skinTap(o: vec2i, uv: vec2f, z: f32) -> f32 {
  let q = clamp(uv, vec2f(0.0), vec2f(SKIN_TILE - 1.001)); let i = o + vec2i(floor(q)); let f = fract(q);
  let a = select(0.0, 1.0, z <= textureLoad(torchMaps, i, 0).r); let b = select(0.0, 1.0, z <= textureLoad(torchMaps, i + vec2i(1, 0), 0).r);
  let c = select(0.0, 1.0, z <= textureLoad(torchMaps, i + vec2i(0, 1), 0).r); let e = select(0.0, 1.0, z <= textureLoad(torchMaps, i + vec2i(1, 1), 0).r);
  return mix(mix(a, b, f.x), mix(c, e, f.x), f.y);
}
fn skinShade(p: vec3f, n: vec3f, rot: f32) -> f32 {
  var vis = 1.0; let L = P.sunDir.xyz;
  for (var k = 0; k < i32(P.moverInfo.x); k++) {
    if (((u32(P.grids.y) >> u32(k)) & 1u) == 0u) { continue; }
    let b = P.sunBoxes[k]; let m = P.movers[k]; let texel = (b.zw - b.xy) / SKIN_TILE; let wide = max(texel.x, texel.y);
    // (moved out along its normal by more as the light grazes it: no shadow of a surface on itself)
    let at = p + n * wide * (1.5 + 2.0 * (1.0 - clamp(dot(n, L), 0.0, 1.0)));
    let d = at - P.eye.xyz; let q = vec2f(dot(d, P.sunBoxU.xyz), dot(d, P.sunBoxV.xyz));
    if (any(q < b.xy) || any(q > b.zw) || !bodyBehind(p, m)) { continue; }
    // (its rows as skin_shadow.wgsl writes them, the rectangle's lowest first: read from the other end, a shadow had its feet where its head is)
    let uv = (q - b.xy) / texel - 0.5;
    let o = vec2i(k & 3, k >> 2u) * i32(SKIN_TILE);
    // (no farther than an empty texel: a point past the body's own depth, the ground a long way behind it, had those for a shadow)
    let z = min(1.0, 0.5 - 0.5 * (dot(at - m.xyz, L) + wide) / m.w);
    var sum = 0.0; var count = 0.0;
    for (var j = 0; j < 7; j++) {
      let s = uv + select(vogel(j - 1, 6, rot) * 5.0, vec2f(0.0), j == 0);
      let v = textureLoad(torchMaps, o + vec2i(clamp(round(s), vec2f(0.0), vec2f(SKIN_TILE - 1.0))), 0).r;
      if (v < z) { sum += z - v; count += 1.0; }
    }
    if (count == 0.0) { continue; }
    // (the sun's size, 0.5 degree: its edge 9 mm wide a metre behind)
    let r = clamp(sum / count * 2.0 * m.w * 0.009 / wide, 0.7, 5.0);
    var lit = 0.0;
    for (var j = 0; j < 8; j++) { lit += skinTap(o, uv + vogel(j, 8, rot + 0.37) * r, z); }
    vis *= lit / 8.0;
  }
  return vis;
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
  let d = p + n * texel * (1.5 + 1.5 * (1.0 - clamp(dot(n, L.xyz), 0.0, 1.0))) * P.sunMapL.w - O.xyz;
  let uv = vec2f(dot(d, U.xyz), dot(d, V.xyz)) / texel + size * 0.5 - 0.5;
  if (any(uv < vec2f(1.0)) || any(uv > vec2f(size - 2.0))) { return vec2f(-1.0, 0.0); }
  let depth = -dot(d, L.xyz) - (texel + 0.02) * P.sunMapL.w;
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
struct SunFade { o: vec4f, u: vec4f, v: vec4f, l: vec4f, f: vec4f };
@group(1) @binding(2) var<uniform> F: SunFade;
// (O.5) sunTap in a map that starts at texel ox along x in the near maps' texture (the fine map, beside the near one).
fn sunTapAt(uv: vec2f, z: f32, size: f32, ox: i32) -> f32 {
  let q = clamp(uv, vec2f(0.0), vec2f(size - 1.001)); let i = vec2i(floor(q)) + vec2i(ox, 0); let f = fract(q);
  let a = select(0.0, 1.0, z <= textureLoad(sunMap, i, 0).r); let b = select(0.0, 1.0, z <= textureLoad(sunMap, i + vec2i(1, 0), 0).r);
  let c = select(0.0, 1.0, z <= textureLoad(sunMap, i + vec2i(0, 1), 0).r); let e = select(0.0, 1.0, z <= textureLoad(sunMap, i + vec2i(1, 1), 0).r);
  return mix(mix(a, b, f.x), mix(c, e, f.x), f.y);
}
// (O.5) The near cascade with its fine map: sunMapIn for the near map (its bounds, its last tenth, its biases; not sunMapBias's
// factor), read in the fine map where that covers the point (over the fifth of it along its edges, one map or the other by the
// pixel's noise): ONE search of the blockers and ONE set of taps, in the map chosen before them (the two maps read one after the
// other cost the lighting +0,3 ms whichever was shown: a branch flattened). The blockers are looked for over the same metres in
// both, their penumbra as wide: a far blocker's shadow is the same, a near one's is sharp in the fine map alone, and a shadow's
// edge moves by 2,3 cm from one map to the next instead of 9,4 (the steps seen on a tool held under branches). (the taps of a
// wide penumbra left to the near map, the fine one for the shadows at the foot of things only: scales along the crowns' shadows
// where the two disagree, and the near map's stripes on the sand's ripples back)
fn sunNearFine(p: vec3f, n: vec3f, rot: f32) -> vec2f {
  let texelN = P.sunMapO.w; let sizeN = P.sunMapU.w;
  var O = P.sunMapO.xyz; var U = P.sunMapU.xyz; var V = P.sunMapV.xyz; var L = P.sunMapL.xyz;
  // (the fine map: where its centre is from the near map's along U and V, its size; the first texel of the map read in the texture)
  var fo = vec2f(P.sunBoxU.w, P.sunBoxV.w); var fs = P.grids.z; var first = 0;
  // (O.10) The map that fades out, for its share of the pixels (F.o.w, 1 to 0; the pixel's noise, which the TAA averages: a
  // fade; without the TAA, a dissolve): the same search and the same taps, in that map, in its place beside the one read now.
  // (and a hash of the point's millimetre: the pixels of a body that moves all have the same noise, 0.5: a tool held in first
  // person went from one map to the other at once, 28 frames into a fade of 32, a jump of 2 to 6 levels)
  // ((B3) without the TAA nothing averages the dissolve: the new map at once)
  if (F.o.w > 0.0 && P.jitter.w < 1.5 && fract(rot * 3.0 + 0.61 + hash3(floor(p * 1000.0))) < F.o.w) { O = F.o.xyz; U = F.u.xyz; V = F.v.xyz; L = F.l.xyz; fo = F.f.xy; fs = F.f.w; first = i32(F.f.z); }
  let lean = 1.5 + 1.5 * (1.0 - clamp(dot(n, L), 0.0, 1.0));
  let dN = p + n * texelN * lean - O;
  let uvN = vec2f(dot(dN, U), dot(dN, V)) / texelN + sizeN * 0.5 - 0.5;
  if (any(uvN < vec2f(1.0)) || any(uvN > vec2f(sizeN - 2.0))) { return vec2f(-1.0, 0.0); }
  let depthN = -dot(dN, L) - texelN - 0.02;
  let inside = clamp(min(min(uvN.x, uvN.y), min(sizeN - uvN.x, sizeN - uvN.y)) / (0.1 * sizeN), 0.0, 1.0);
  // (the receiver's plane: its depth changes by slope per metre across the map)
  let slope = vec2f(dot(n, U), dot(n, V)) / max(dot(n, L), 0.25);
  var texel = texelN; var size = sizeN; var ox = first; var uv = uvN; var depth = depthN; var fine = false;
  if (P.grids.w > 0.0 && fs > 0.0) {
    let tf = P.grids.w; let sf = fs;
    let dF = p + n * tf * lean - (O + U * fo.x + V * fo.y);
    let uvF = vec2f(dot(dF, U), dot(dF, V)) / tf + sf * 0.5 - 0.5;
    if ((min(min(uvF.x, uvF.y), min(sf - uvF.x, sf - uvF.y)) - 2.0) / (0.2 * sf) > fract(rot)) {
      texel = tf; size = sf; ox = first + i32(sizeN); uv = uvF; depth = -dot(dF, L) - tf - 0.02; fine = true;
    }
  }
  let most = clamp(P.sunMapV.w * 25.0 / texel, 2.0, select(32.0, 160.0, fine));
  var sum = 0.0; var count = 0.0;
  for (var k = 0; k < 7; k++) {
    let o = select(vogel(k - 1, 6, rot) * most, vec2f(0.0), k == 0); let z = depth + dot(o, slope) * texel;
    let v = textureLoad(sunMap, vec2i(clamp(round(uv + o), vec2f(0.0), vec2f(size - 1.0))) + vec2i(ox, 0), 0).r;
    if (v < z) { sum += z - v; count += 1.0; }
  }
  if (count == 0.0) { return vec2f(1.0, inside); }
  let w = clamp(sum / count * P.sunMapV.w / texel, 1.0, most);
  var vis = 0.0;
  for (var k = 0; k < 8; k++) { let o = vogel(k, 8, rot + 0.37) * w; vis += sunTapAt(uv + o, depth + dot(o, slope) * texel, size, ox); }
  if (P.jitter.w > 1.5 && vis > 0.0 && vis < 8.0) {
    for (var k = 0; k < 8; k++) { let o = vogel(k, 8, rot + 0.87) * w; vis += sunTapAt(uv + o, depth + dot(o, slope) * texel, size, ox); }
    return vec2f(vis / 16.0, inside);
  }
  return vec2f(vis / 8.0, inside);
}
// The sun's visibility from its maps: the near cascade, else (and over its last tenth) the far one, else (beyond them) no shadow;
// -1 without maps. rot: the pixel's noise (turns the taps).
fn sunMapVis(p: vec3f, n: vec3f, rot: f32) -> f32 {
  if (P.sunMapV.w <= 0.0) { return -1.0; }
  let a = sunNearFine(p, n, rot);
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
// (phase 41.5) The far map's world sheet (W: its centre and texel, its size and the texel it starts at along x in the far maps' texture;
// along the far map's axes, its plane farther up the light): one bilinear tap (its texels of ~12 m a penumbra already; a second
// sunMapIn in a branch was the fine map's +0,3 ms) at a point of the light's ray to p: p moved out along its normal beyond the far
// map, where the far map's ray to p starts within it (a ridge farther up the light than the far map's plane), between them over the
// far map's last tenth. ms: the maps' visibility before, times this one; beyond the sheet (over its last tenth), ms.
struct SunWorld { o: vec4f, s: vec4f, wideO: vec4f, wideS: vec4f };
@group(1) @binding(6) var<uniform> W: SunWorld;
// Its widest sheet, as far as one sees, in texels of ~40 m: what casts beyond the world sheet. inWorld: how far inside that one p is (1: what
// is within it is told there, finer; asked here from where its ray to p starts).
fn sunWide(p: vec3f, n: vec3f, inWorld: f32) -> f32 {
  if (W.wideS.x <= 0.0) { return 1.0; }
  let U = P.sunFarU.xyz; let V = P.sunFarV.xyz; let L = P.sunFarL.xyz; let texel = W.wideO.w; let size = W.wideS.x;
  let out = p + n * texel * (1.0 + 0.5 * (1.0 - clamp(dot(n, L), 0.0, 1.0)));
  let d = mix(out, p + L * (-dot(p - W.o.xyz, L)), inWorld) - W.wideO.xyz;
  let uv = vec2f(dot(d, U), dot(d, V)) / texel + size * 0.5 - 0.5;
  if (any(uv < vec2f(1.0)) || any(uv > vec2f(size - 2.0))) { return 1.0; }
  let z = -dot(d, L) - texel;
  let i = vec2i(floor(uv)) + vec2i(i32(W.wideS.y), 0); let f = fract(uv);
  let a = select(0.0, 1.0, z <= textureLoad(sunFar, i, 0).r); let b = select(0.0, 1.0, z <= textureLoad(sunFar, i + vec2i(1, 0), 0).r);
  let c = select(0.0, 1.0, z <= textureLoad(sunFar, i + vec2i(0, 1), 0).r); let e = select(0.0, 1.0, z <= textureLoad(sunFar, i + vec2i(1, 1), 0).r);
  let edge = clamp(min(min(uv.x, uv.y), min(size - uv.x, size - uv.y)) / (0.1 * size), 0.0, 1.0);
  return mix(1.0, mix(mix(a, b, f.x), mix(c, e, f.x), f.y), edge);
}
fn sunWorld(p: vec3f, n: vec3f, ms: f32) -> f32 {
  if (W.s.x <= 0.0) { return ms; }
  let U = P.sunFarU.xyz; let V = P.sunFarV.xyz; let L = P.sunFarL.xyz; let texel = W.o.w; let size = W.s.x;
  let df = p - P.sunFarO.xyz; let sf = P.sunFarU.w;
  let uvf = vec2f(dot(df, U), dot(df, V)) / P.sunFarO.w + sf * 0.5 - 0.5;
  let inside = select(0.0, clamp(min(min(uvf.x, uvf.y), min(sf - uvf.x, sf - uvf.y)) / (0.1 * sf), 0.0, 1.0), P.sunFarV.w > 0.0);
  let out = p + n * texel * (1.5 + 1.5 * (1.0 - clamp(dot(n, L), 0.0, 1.0)));
  let d = mix(out, p + L * (-dot(df, L)), inside) - W.o.xyz;
  let uv = vec2f(dot(d, U), dot(d, V)) / texel + size * 0.5 - 0.5;
  if (any(uv < vec2f(1.0)) || any(uv > vec2f(size - 2.0))) { return ms * sunWide(p, n, 0.0); }
  let z = -dot(d, L) - texel;
  let q = clamp(uv, vec2f(0.0), vec2f(size - 1.001)); let i = vec2i(floor(q)) + vec2i(i32(W.s.y), 0); let f = fract(q);
  let a = select(0.0, 1.0, z <= textureLoad(sunFar, i, 0).r); let b = select(0.0, 1.0, z <= textureLoad(sunFar, i + vec2i(1, 0), 0).r);
  let c = select(0.0, 1.0, z <= textureLoad(sunFar, i + vec2i(0, 1), 0).r); let e = select(0.0, 1.0, z <= textureLoad(sunFar, i + vec2i(1, 1), 0).r);
  let edge = clamp(min(min(uv.x, uv.y), min(size - uv.x, size - uv.y)) / (0.1 * size), 0.0, 1.0);
  return ms * mix(1.0, mix(mix(a, b, f.x), mix(c, e, f.x), f.y), edge) * sunWide(p, n, edge);
}
// A sunlit surface receives more sky. Blend through sunrise, grazing incidence and the last part of
// the penumbra. A hard gate at any one of these switched the entire sky contribution in a single frame.
fn sunlitSky(local: f32, visibility: f32, incidence: f32, elevation: f32) -> f32 {
  let t = clamp((vec3f(visibility, incidence, elevation) - vec3f(0.75, 0.0, 0.02)) * vec3f(4.0, 10.0, 6.25), vec3f(0.0), vec3f(1.0));
  let w = t * t * (vec3f(3.0) - 2.0 * t);
  return local + (1.0 - local) * w.x * w.y * w.z;
}
// The light volume moves in eight-cell steps, the blend follows the eye continuously. Keep four cells for the
// largest offset to the nearest step (lighting.rs:grid_base) and two for the filter footprint on both sides.
fn gridWeight(offset: vec3f, dims: vec3f, fade: f32) -> f32 {
  let margin = dims * 0.5 - abs(offset) - vec3f(6.0);
  return clamp(min(min(margin.x, margin.z) / fade, margin.y / min(fade, 12.0)), 0.0, 1.0);
}
// Sky, torch and blend weight. Coarse cells of 1.28 m use a cubic B-spline (eight filtered reads).
fn gridAt(t: texture_3d<f32>, p: vec3f, n: vec3f, info: vec4f, wrap: vec4f, off: f32, cubic: bool, fade: f32) -> vec3f {
  let offset = (p + n * off - P.eye.xyz) * 100.0;
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + offset) / info.w;
  let edge = gridWeight(offset / info.w, info.xyz, fade);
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
  let offset = (p + n * 0.24 - P.eye.xyz) * 100.0;
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + offset) / 16.0;
  let edge = gridWeight(offset / 16.0, dims, 12.0);
  if (edge <= 0.0) { return 1.0; }
  let t1 = normalize(cross(n, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.7))) * 1.5; let t2 = cross(n, t1);
  let at = q + P.skyGridWrap.xyz;
  var full = textureSampleLevel(skyGrid, skySampler, at / dims, 0.0).a;
  full += textureSampleLevel(skyGrid, skySampler, (at + t1) / dims, 0.0).a + textureSampleLevel(skyGrid, skySampler, (at - t1) / dims, 0.0).a;
  full += textureSampleLevel(skyGrid, skySampler, (at + t2) / dims, 0.0).a + textureSampleLevel(skyGrid, skySampler, (at - t2) / dims, 0.0).a;
  return 1.0 - P.skyGridInfo.w * edge * full / 5.0;
}
// The colour of the light grid's torches: the lights' in it (P.rainbow.w, a byte each from 0 to 2), or a fire's.
fn torchTint() -> vec3f {
  if (P.rainbow.w <= 0.0) { return vec3f(1.6, 1.1, 0.55); }
  let c = u32(P.rainbow.w); return vec3f(f32(c & 255u), f32((c >> 8u) & 255u), f32(c >> 16u)) * (2.0 / 255.0);
}
// Preserve the original window in dark enclosures. Let a wall that
// receives daylight blend across a wider distance as the eye moves.
fn distantSkyWeight(radial: f32, sky: f32, edge: f32) -> f32 {
  let r = clamp((radial - 0.15) / 0.85, 0.0, 1.0);
  let rounded = 1.0 - r * r * (3.0 - 2.0 * r);
  let light = clamp(4.0 * sky, 0.0, 1.0);
  return edge + (rounded - edge) * light * light * (3.0 - 2.0 * light);
}
// With a single axial sky ray, the lip of an overhang would shadow a
// vertical face all at once. Estimate lateral fill over a contact scale.
// A horizontal surface facing a roof keeps most of its shade.
fn lateralSky(travel: f32, vertical: f32) -> f32 {
  let side = travel * travel / (travel * travel + 0.36);
  let overhead = 0.36 * travel / (travel + 0.50);
  return side + (overhead - side) * vertical;
}
fn gridLight(p: vec3f, n: vec3f) -> vec2f {
  var sky = 1.0; var torch = 0.0;
  let f = gridAt(skyGrid, p, n, vec4f(P.skyGridInfo.xyz, 16.0), P.skyGridWrap, 0.12, false, P.grids.x);
  // (the coarse grid only where the fine one does not cover the point)
  if (P.coarseLo.w > 0.0 && f.z < 1.0) {
    let c = gridAt(coarseGrid, p, n, P.coarseInfo, P.coarseWrap, 0.7, P.coarseLo.w > 1.5, 6.0);
    // Fade distant sky across a rounded volume instead of a thin slab.
    let radius = max(vec3f(1.0), 0.01 * P.coarseInfo.w * (0.5 * P.coarseInfo.xyz - vec3f(6.0)));
    let radial = length((p + n * 0.7 - P.eye.xyz) / radius);
    let weight = distantSkyWeight(radial, c.x, c.z);
    sky = mix(1.0, c.x, weight);
    torch = c.y * c.z;
  }
  sky = mix(sky, f.x, f.z); torch = mix(torch, f.y, f.z);
  return vec2f(sky, torch * P.skyGridLo.w / 4.0);
}
// The sun's bounce at point p (normal n, phase 26.4): its grid's, half the fine one's resolution (cell mod its dims: a repeating
// read), faded at the fine window's edge, times P.extras.z; it comes up from the sunlit ground, so it lights what faces down and
// sideways (ceilings, walls, the underside of overhangs and crowns) and not the ground itself (a floor lit by its own light).
fn gridBounce(p: vec3f, n: vec3f) -> vec3f {
  if (P.extras.z <= 0.0) { return vec3f(0.0); }
  let dims = P.skyGridInfo.xyz;
  let offset = (p + n * 0.12 - P.eye.xyz) * 100.0;
  let q = (vec3f(P.treeEye.xyz) + P.treeEyeFrac.xyz + offset) / 16.0;
  let edge = gridWeight(offset / 16.0, dims, 12.0);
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
// The view's hit from its own pass (viewShader, session 66): viewA its normal and its distance, viewB its voxel (22 bits along x and y, 24
// along z: from the corner of the window of the tree's roots, 2²¹ voxels for 16 roots of level 13), its object's slot + 1 (10 bits above x
// and above y), its matter (8 bits above z), its info. (20 bits before phase 41: a voxel beyond 10.5 km of the corner ran into the object
// and the matter, every entry drawn as the next one's.)
@group(1) @binding(0) var viewA: texture_2d<f32>;
@group(1) @binding(1) var viewB: texture_2d<i32>;
fn viewHit(q: vec2i) -> Hit {
  let a = textureLoad(viewA, q, 0); let b = vec4u(textureLoad(viewB, q, 0));
  var h: Hit; h.t = a.w; h.n = a.xyz; h.info = i32(b.w);
  h.voxel = vec3i(b.xyz & vec3u(0x3fffffu, 0x3fffffu, 0xffffffu)); h.id = i32((b.x >> 22u) | ((b.y >> 22u) << 10u)) - 1; h.material = i32(b.z >> 24u);
  // (as treeTrace sets them: the cell's size from its level, its centre; none met: trace's own)
  let level = u32((h.info >> 24u) & 15); let cellM = f32(1u << level) * 0.01;
  h.cell = select(cellM, 0.01, h.id < 0); h.local = select((vec3f(h.voxel >> vec3u(level)) + 0.5) * cellM, vec3f(0.0), h.id < 0);
  return h;
}
@group(1) @binding(7) var<storage, read> SV: array<vec2u>;
var<private> surfIn: vec2u = vec2u(0u);
var<private> surfOn: bool = false;
fn surfAlbedo() -> vec3f { let c = vec3f(f32(surfIn.x & 255u), f32((surfIn.x >> 8u) & 255u), f32((surfIn.x >> 16u) & 255u)) / 255.0; return c * c; }
fn surfAo() -> f32 { return f32(surfIn.x >> 24u) / 255.0; }
fn surfRough() -> f32 { return f32((surfIn.y >> 1u) & 127u) / 127.0; }
fn surfNormal() -> vec3f {
  let e = vec2f(f32((surfIn.y >> 8u) & 4095u), f32(surfIn.y >> 20u)) / 4095.0 * 2.0 - 1.0;
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0); n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}
// (a: the contact shadows; the rest, close_up.rs: b the sea's level, how high and how much it wets, the cut's rules; c the terrain's corner; d the sea's map:
// its corner x, z, its cells a metre, its cells a side; the cut's rules; a bit a cell of the sea's map)
struct Contact { a: vec4f, b: vec4f, c: vec4f, d: vec4f, cut: array<vec4i, 28>, sea: array<vec4u, 2048> };
@group(1) @binding(8) var<uniform> CS: Contact;
fn contactShadow(p: vec3f, n: vec3f, t: f32, jitter: f32) -> f32 {
  let aspect = P.resolution.x / P.resolution.y; let len = CS.a.x * (1.0 + 0.05 * t); let steps = i32(CS.a.y);
  let start = p + n * (0.01 + 0.002 * t);
  for (var i = 1; i <= steps; i++) {
    let q = start + P.sunDir.xyz * (len * (f32(i) - jitter) / f32(steps));
    let v = q - P.eye.xyz; let z = dot(v, P.forward.xyz);
    if (z < 0.05) { break; }
    let s = vec2f(dot(v, P.right.xyz) / (P.fov * aspect * z), dot(v, P.up.xyz) / (P.fov * z));
    if (any(abs(s) >= vec2f(1.0))) { break; }
    let seen = textureLoad(viewA, vec2i((vec2f(s.x, -s.y) * 0.5 + 0.5) * P.resolution), 0).w;
    let d = length(v);
    if (seen > 0.0 && seen < d - 0.02 * (1.0 + 0.02 * d) && d - seen < CS.a.z * (1.0 + 0.05 * d)) { return 1.0 - CS.a.w; }
  }
  return 1.0;
}
// ---- The matters seen close: what a look and a scene ask of them (docs/architecture/matters.md). The same text in ray_phase42.wgsl and
// ray_phase42_toon.wgsl (close_up.rs checks it). Called under MATTERS alone (`if (MATTERS) { … }`, never `MATTERS && …`: that one goes through a variable, and
// left 0.04 ms in the pass it should not be in): a scene that asks for none is compiled without.
// (a look's own words, packed by close_up.rs where an opaque look without a light of its own has nothing: its tint's three, then its intensity)
fn closeWord(l: i32, k: i32) -> u32 {
  let one = lookPart(l, 1);
  if (one.z < 0.999 || any(lookPart(l, 3).xyz > vec3f(0.0))) { return 0u; }
  let t = lookPart(l, 2).xyz;
  return u32(select(select(select(one.w, t.z, k == 2), t.y, k == 1), t.x, k == 0) + 0.5);
}
fn closeShare(w: u32, k: u32) -> f32 { return f32((w >> (8u * k)) & 255u) / 255.0; }
// What the pixel's own hit has of them, worked out once after the rays' loop: how its surface turns (1 an edge, -1 a hollow, 0 flat) and the
// share of the sun that comes through its matter.
var<private> closeCurve: f32 = 0.0;
var<private> closeSun: f32 = 0.0;
// (and the shade of its block of rock, how deep in a fissure it is)
var<private> closeCut: vec2f = vec2f(0.0);
// How the surface turns about p (normal n, t m away) over reach m, read in the image: points of its plane all around, and how far under it or over
// it the surface is seen there. What passes in front is left out; what is far behind is past an edge. (never under three pixels, gone where that
// is three times the reach: a far crest is no drawn line)
// (all of it along the camera's axes, the point seen through a pixel from the view's depth, which this pass has where the others have the beams: twelve
// points a pixel, worked out in the world and read in `viewA`, took 0.65 ms, a seventh of the pass)
fn alongEye(v: vec3f) -> vec3f { return vec3f(dot(v, P.right.xyz), dot(v, P.up.xyz), dot(v, P.forward.xyz)); }
// (four points at once, their reads side by side and nothing decided between two of them: one after the other, each waited for the last's)
fn curveSeen(q: vec2f) -> f32 { return textureLoad(beam, vec2i(clamp(q, vec2f(0.0), P.resolution - 1.0)), 0).r; }
fn curveFour(at: vec3f, a: vec3f, b: vec3f, n: vec3f, wide: vec2f, slack: f32, r: f32, t: f32, x: vec4f, y: vec4f, l: vec4f) -> vec3f {
  let vx = at.x + a.x * x + b.x * y; let vy = at.y + a.y * x + b.y * y; let vz = max(at.z + a.z * x + b.z * y, vec4f(0.05));
  let sx = vx / (wide.x * vz); let sy = vy / (wide.y * vz);
  let qx = floor((0.5 + 0.5 * sx) * P.resolution.x - P.jitter.x); let qy = floor((0.5 - 0.5 * sy) * P.resolution.y - P.jitter.y);
  let d = vec4f(curveSeen(vec2f(qx.x, qy.x)), curveSeen(vec2f(qx.y, qy.y)), curveSeen(vec2f(qx.z, qy.z)), curveSeen(vec2f(qx.w, qy.w)));
  let z = P.depthFar * P.depthNear / (P.depthFar - d * (P.depthFar - P.depthNear)); let behind = (z / vz - 1.0) * t;
  let cx = ((qx + 0.5 + P.jitter.x) / P.resolution.x * 2.0 - 1.0) * wide.x * z; let cy = (1.0 - (qy + 0.5 + P.jitter.y) / P.resolution.y * 2.0) * wide.y * z;
  let m = l * r; let off = (cx - at.x) * n.x + (cy - at.y) * n.y + (z - at.z) * n.z;
  let use4 = select(vec4f(0.0), vec4f(1.0), (abs(sx) < vec4f(0.999)) & (abs(sy) < vec4f(0.999)) & (vz > vec4f(0.05)) & (behind >= vec4f(-slack)));
  return vec3f(dot(use4, select(clamp(-off, -m, m), m, behind > vec4f(slack))), dot(use4, m), dot(use4, vec4f(1.0)));
}
fn curveAt(p: vec3f, n: vec3f, t: f32, reach: f32) -> f32 {
  let pix = t * 2.0 * P.fov / P.resolution.y; let r = max(reach, 3.0 * pix);
  let kept = 1.0 - smoothstep(0.9, 3.0, 3.0 * pix / reach);
  if (kept <= 0.0) { return 0.0; }
  let a = normalize(cross(n, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.7)));
  let at = alongEye(p - P.eye.xyz); let nc = alongEye(n); let ac = alongEye(a) * r; let bc = alongEye(cross(n, a)) * r;
  let slack = 2.0 * r + 2.0 * pix / max(abs(dot(nc, at)) / t, 0.05); let wide = vec2f(P.fov * P.resolution.x / P.resolution.y, P.fov);
  // (vogel(k, 12, 0.13))
  var four = vec3f(0.0, 1e-4, 0.0);
  four += curveFour(at, ac, bc, nc, wide, slack, r, t, vec4f(0.139733, -0.352555, 0.358769, -0.087493), vec4f(0.148800, -0.026557, -0.282166, 0.532927), vec4f(0.204124, 0.353553, 0.456435, 0.540062));
  four += curveFour(at, ac, bc, nc, wide, slack, r, t, vec4f(-0.335035, 0.655913, -0.648904, 0.262002), vec4f(-0.512593, 0.167663, 0.347261, -0.745892), vec4f(0.612372, 0.677003, 0.735980, 0.790569));
  four += curveFour(at, ac, bc, nc, wide, slack, r, t, vec4f(0.330713, -0.810480, 0.889012, -0.480350), vec4f(0.773927, -0.367136, -0.290958, 0.852993), vec4f(0.841625, 0.889757, 0.935414, 0.978945));
  return select(0.0, kept * four.x / four.y, four.z > 4.0);
}
// The sun's light that comes through a matter to p: by how far behind the first of it the sun meets p is (its maps', a texel or two around), all
// of it at 0, a third left 30 cm in. -1 where no map covers p.
fn closeThrough(p: vec3f, rot: f32) -> f32 {
  if (P.sunMapV.w <= 0.0) { return -1.0; }
  var sum = 0.0; var count = 0.0;
  for (var m = 0; m < 2; m++) {
    let O = select(P.sunFarO, P.sunMapO, m == 0); let U = select(P.sunFarU, P.sunMapU, m == 0); let V = select(P.sunFarV, P.sunMapV, m == 0); let L = select(P.sunFarL, P.sunMapL, m == 0);
    if (V.w <= 0.0) { break; }
    let d = p - O.xyz; let uv = vec2f(dot(d, U.xyz), dot(d, V.xyz)) / O.w + U.w * 0.5 - 0.5;
    if (any(uv < vec2f(4.0)) || any(uv > vec2f(U.w - 5.0))) { continue; }
    let z = -dot(d, L.xyz);
    for (var k = 0; k < 6; k++) {
      let q = vec2i(round(uv + vogel(k, 6, rot) * 1.6));
      var v = 0.0; if (m == 0) { v = textureLoad(sunMap, q, 0).r; } else { v = textureLoad(sunFar, q, 0).r; }
      sum += exp(-max(z - v - 0.5 * O.w, 0.0) / 0.3); count += 1.0;
    }
    break;
  }
  return select(-1.0, sum / count, count > 0.0);
}
// How a displaced rock is cut, worked out again where it is looked at: the rules of terrain_gen.wgsl (dspRuleAt) for their blocks and their
// fissures alone, by the same hashes, so both are where the generator put them, at any distance. CS.cut: the rules' frame, then each rule, as
// the generator has them (lengths in voxels). (its hash, ruleHash, in two: the place's and the seed's products apart, the next place's by adding)
const CUT_K = vec3u(0x9e3779b1u, 0x85ebca77u, 0xc2b2ae3du);
fn cutMix(v: u32) -> u32 {
  var h = (v ^ (v >> 15u)) * 0x2c1b3c6du; h = (h ^ (h >> 12u)) * 0x297a2d39u;
  return h ^ (h >> 15u);
}
fn cutSeed(s: i32) -> u32 { return bitcast<u32>(s) * CUT_K.z; }
// (a place's number back from its product: times the product's inverse)
fn cutUnplace(v: u32) -> u32 { return v * 0xe8b2f51u; }
fn cutPlace(p: vec2f) -> vec2u { return bitcast<vec2u>(vec2i(p)) * CUT_K.xy; }
// (-16384 to 16383)
fn cutNoise(p: vec2f, size: vec2f, seed: i32) -> f32 {
  let q = p / size; let c = floor(q); let t = q - c; let f = t * t * (3.0 - 2.0 * t);
  let i = cutPlace(c); let j = i + CUT_K.xy; let s = cutSeed(seed);
  let h = vec4f(vec4u(cutMix(i.x ^ i.y ^ s), cutMix(j.x ^ i.y ^ s), cutMix(i.x ^ j.y ^ s), cutMix(j.x ^ j.y ^ s)) & vec4u(32767u));
  let v = mix(h.xz, h.yw, f.x);
  return mix(v.x, v.y, f.y) - 16384.0;
}
fn cutStrength(hash: u32) -> f32 { let v = f32((hash >> 10u) & 255u); return v * v / 256.0; }
// (how deep in a fissure: t voxels from its middle, open as f, 0 to 256)
fn cutDeep(t: f32, crack: vec2f, f: f32) -> f32 {
  let w = crack.x * (64.0 + 0.75 * f) / 256.0;
  return select(clamp(1.0 - t / max(w, 1e-3), 0.0, 1.0) * min(crack.y * f / (256.0 * 24.0), 1.0), 0.0, f <= 0.0);
}
// (rule k at a place along the wall and up it, its bends counted or not: its block's draw, -1 to 1, and how deep in its fissures)
fn cutRule(k: i32, p0: vec2f, bent0: vec2f, fam: i32) -> vec2f {
  let a = CS.cut[4 * k]; let b = vec4f(CS.cut[4 * k + 1]); let c = CS.cut[4 * k + 2]; let g = vec2f(CS.cut[4 * k + 3].xy);
  let seed = c.z ^ (fam * 0x3c6ef35f); let l = vec2f(a.yz);
  let lean = g.x * f32(1 - 2 * fam) / 256.0; let up = a.x == 1;
  let bent = bent0 + select(vec2f(lean * bent0.y, 0.0), vec2f(0.0, lean * bent0.x), up);
  var h = 0u; var deep = 0.0;
  if (a.x == 4) {
    let q = bent / l; let e = floor(q) - 1.0; let i = cutPlace(e); let s = cutSeed(seed);
    var best = 1e9; var next = 1e9; var hn = 0u;
    for (var j = 0u; j < 9u; j++) {
      let o = vec2u(j % 3u, j / 3u); let m = i + o * CUT_K.xy; let v = cutMix(m.x ^ m.y ^ s);
      let d = length(q - e - vec2f(o) - 0.5 - (vec2f(vec2u(v, v >> 10u) & vec2u(1023u)) - 512.0) * b.x / 262144.0);
      if (d < best) { next = best; hn = h; best = d; h = v; } else if (d < next) { next = d; hn = v; }
    }
    let edge = (h + hn) * 0x85ebca6bu;
    deep = cutDeep((next - best) * 0.5 * min(l.x, l.y), b.zw, cutStrength(edge ^ (edge >> 15u)));
    h = (h * 0x9e3779b1u) ^ (h >> 7u);
  } else {
    // (the fissures that run through, then those of the block between two of them)
    var own = 17u * CUT_K.y; var s = cutSeed(seed); var block = 0u;
    for (var j = 0; j < 2; j++) {
      let across = up == (j == 0); let w = select(l.x, l.y, across); let p = select(bent.x, bent.y, across) / w;
      let i = floor(p); let m = bitcast<u32>(i32(i)) * CUT_K.x;
      // (its step's two lines, each moved by its draw; past one of them, the next)
      var lo = i + (f32(cutMix(m ^ own ^ s) & 1023u) - 512.0) * b.x / 262144.0;
      var hi = i + 1.0 + (f32(cutMix((m + CUT_K.x) ^ own ^ s) & 1023u) - 512.0) * b.x / 262144.0;
      block = m;
      if (p < lo) { block = m - CUT_K.x; hi = lo; lo = i - 1.0 + (f32(cutMix(block ^ own ^ s) & 1023u) - 512.0) * b.x / 262144.0; }
      else if (p >= hi) { block = m + CUT_K.x; lo = hi; hi = i + 2.0 + (f32(cutMix((block + CUT_K.x) ^ own ^ s) & 1023u) - 512.0) * b.x / 262144.0; }
      let edge = select(block + CUT_K.x, block, p - lo < hi - p); let t = min(p - lo, hi - p) * w;
      if (t < b.z) {
        var f = cutStrength(cutMix(edge ^ own ^ s));
        if (j == 0) {
          // (how open the one that runs through is where it is)
          let po = select(bent.y, bent.x, up) / (0.75 * select(l.y, l.x, up)); let oc = floor(po); let u = po - oc;
          let on = cutPlace(vec2f(oc, 0.0)).x; let os = cutSeed(seed ^ 0x0b5f) ^ (cutUnplace(edge) * CUT_K.y);
          f *= clamp(mix(f32(cutMix(on ^ os) & 1023u), f32(cutMix((on + CUT_K.x) ^ os) & 1023u), u * u * (3.0 - 2.0 * u)) * 0.5 - 224.0, 0.0, 256.0) / 256.0;
        }
        deep = max(deep, select(0.5, 1.0, j == 0) * cutDeep(t, b.zw, f));
      }
      if (j == 0) { own = cutUnplace(block) * CUT_K.y; h = block; s = cutSeed(seed ^ 0x51ed270b); }
    }
    h = cutMix(h ^ (cutUnplace(block) * CUT_K.y) ^ cutSeed(seed ^ 0x2c1b3c6d));
  }
  // (less where the rule leaves the wall massive)
  if (deep > 0.0 && g.y > 0.0) { deep *= 1.0 - g.y * clamp(128.0 - cutNoise(p0, 4.0 * l, seed ^ 0x3ad7) / 48.0, 0.0, 256.0) / 65536.0; }
  // (a draw of its own: not the one its face stands out by)
  return vec2f(f32((h * 0x2545f491u) >> 22u) / 511.5 - 1.0, deep);
}
// The bends of the fissures at place q along a family's walls and up them (voxels): three octaves along the wall, three up it.
fn cutBend(q: vec2f, fam: i32) -> vec2f {
  let bend = vec4f(CS.cut[2]); let seed = CS.cut[3].x ^ (fam * 0x3c6ef35f);
  var out = vec2f(0.0);
  if (all(bend.zw == vec2f(0.0))) { return out; }
  for (var o = 0; o < 6; o++) {
    let k = o % 3; let s = seed ^ (0x2545 + 0x6c8e * (o / 3)) ^ select(select(0x2468, 0x1357, k == 1), 0, k == 0);
    let size = max(floor(bend.xy / select(select(9.0, 3.0, k == 1), 1.0, k == 0)), vec2f(2.0));
    let n = cutNoise(q, size, s) * f32(4 >> u32(k)) / (16.0 * 7.0 * 1024.0);
    out += select(vec2f(n * bend.z, 0.0), vec2f(0.0, n * bend.w), o > 2);
  }
  return out;
}
// What all the rules make of place q: the draws of their blocks, weighed by their depth (-1 to 1), and how deep in their fissures it is; one finer than
// the pixel (pix, voxels) fades.
fn cutAt(q: vec2f, fam: i32, pix: f32) -> vec2f {
  let bent = q + cutBend(q, fam); var tone = 0.0; var deep = 0.0;
  for (var k = 1; k <= i32(CS.b.w); k++) {
    let r = cutRule(k, q, bent, fam);
    tone += f32(CS.cut[4 * k].w) * r.x; deep = max(deep, r.y * (1.0 - smoothstep(0.5, 2.0, pix / f32(max(CS.cut[4 * k + 1].z, 1)))));
  }
  return vec2f(tone / max(f32(CS.cut[3].z), 1.0), deep);
}
// At point p of a wall that faces n: the shade drawn for the block it is in (-1 to 1), how deep in a fissure it is; nothing over flat ground, where the
// rules do not act. (a wall shows the family of joints it faces; between the two, one or the other by the pixel's draw: both cost twice as much)
fn rockCut(p: vec3f, n: vec3f, pix: f32, draw: f32) -> vec2f {
  let wall = 1.0 - smoothstep(0.5, 0.8, n.y);
  if (CS.b.w < 1.0 || wall <= 0.0) { return vec2f(0.0); }
  let t = vec4f(CS.cut[1]); let face = vec2f(dot(n.xz, t.xy), dot(n.xz, vec2f(-t.y, t.x)));
  let fam = select(1, 0, smoothstep(0.4, 0.6, face.x * face.x / max(dot(face, face), 1e-4)) > draw);
  let v = (p - CS.c.xyz) * 100.0; let a = (v.x * t.x + v.z * t.y) / 512.0; let b = (v.z * t.x - v.x * t.y) / 512.0;
  var l = select(vec2f(a, b), vec2f(b, a), fam == 0); let wander = f32(CS.cut[2].z);
  if (wander != 0.0) { l.x += wander / 16384.0 * cutNoise(l.yx, vec2f(2.0, 8.0) * f32(CS.cut[2].x), CS.cut[3].x ^ select(0x19e5, 0x7a3d, fam == 0)); }
  return wall * cutAt(vec2f(l.x, v.y + (t.z * a + t.w * b) / 256.0), fam, pix * 100.0);
}
// A layer's mask by the turn of the surface (its word: the two ends, 8 bits each): flat for what is seen in a mirror or through a pane.
fn closeMask(word: f32) -> f32 { let w = u32(word + 0.5); return lyRamp(f32(w & 255u) / 127.0 - 1.0, f32((w >> 8u) & 255u) / 127.0 - 1.0, select(0.0, closeCurve, surfOn)); }
// What a look has of its own close to, over its colour and its layers: its relief finer than a voxel, the shade of its block of rock and the depth
// of its fissures, its edges and its hollows. The colour, how much of the sky its hollows leave, its relief's gradient.
struct CloseUp { base: vec3f, ao: f32, grad: vec3f };
fn closeUp(look: i32, base: vec3f, h: Hit, point: vec3f) -> CloseUp {
  var c = CloseUp(base, 1.0, vec3f(0.0));
  // (the point in metres in its object's frame, as the layers read it; the pixel's size there)
  let rq = obj(2, max(h.id, 0)); let tree = h.id == TREE_ID; let foot = h.t * 2.0 * P.fov / P.resolution.y;
  let at = select((rotateQ(point - P.eye.xyz, vec4f(-rq.xyz, rq.w)) * 100.0 + obj(7, max(h.id, 0)).xyz + obj(4, max(h.id, 0)).xyz) * 0.01, point, tree);
  let w0 = closeWord(look, 0); let w1 = closeWord(look, 1); let w2 = closeWord(look, 2);
  let size = 0.002 * exp2(closeShare(w1, 0u) * 5.643856);
  if ((w1 >> 8u) != 0u && 3.0 * foot < size) {
    // (rougher here, smoother there: the same grain all over is plaster)
    let rough = clamp(0.75 + 1.1 * lyValue(at / (14.0 * size), 137).x, 0.15, 1.5);
    let v = lyFbmGradient(at / size, 131, 3, foot, size, false); let pit = smoothstep(0.1, 0.6, -v.x);
    let grad = 0.35 * rough * closeShare(w1, 1u) * v.yzw; c.grad = select(rotateQ(grad, rq), grad, tree); c.ao = 1.0 - 0.5 * rough * closeShare(w1, 1u) * pit;
    c.base *= 1.0 + rough * closeShare(w1, 2u) * (0.25 * v.x - 0.4 * pit);
  }
  if (any(closeCut != vec2f(0.0))) {
    let tone = closeCut.x * closeShare(w2, 0u);
    c.base *= (1.0 + 0.3 * tone) * mix(vec3f(1.0), vec3f(1.05, 1.0, 0.92), clamp(-tone, -1.0, 1.0));
    let warm = closeWord(look, 3); let e = vec3f(closeShare(warm, 0u), closeShare(warm, 1u), closeShare(warm, 2u));
    c.base = mix(c.base, e * e, closeCut.y * closeShare(w2, 1u));
  }
  // (worn edges: paler and greyer, bounded: snow stays snow; hollows: what gathers there, dark and a little warm)
  let edge = closeShare(w0, 1u) * smoothstep(0.06, 0.4, closeCurve); let hollow = closeShare(w0, 2u) * smoothstep(0.06, 0.45, -closeCurve);
  c.base = mix(c.base, min(mix(c.base, vec3f(dot(c.base, vec3f(0.3, 0.5, 0.2))), 0.3) * 1.6 + 0.03, max(c.base, vec3f(0.92))), edge);
  c.base *= mix(vec3f(1.0), vec3f(0.34, 0.30, 0.26), hollow);
  return c;
}
// The sun through its matter: a leaf's light is yellower than its colour, and strongest looking into the sun (times its colour).
fn closeLight(rd: vec3f, n: vec3f, sunVis: f32) -> vec3f {
  let into = pow(max(dot(rd, P.sunDir.xyz), 0.0), 3.0);
  return vec3f(1.35, 1.2, 0.45) * P.sunColor.xyz * (closeSun * (0.25 + 1.1 * into) * (1.0 - 0.7 * max(0.0, dot(n, P.sunDir.xyz)) * sunVis));
}
// How wet the sea keeps the ground at point p (normal n), in it or beside it: 0 to the strength asked. CS.b: its level, how high it wets (m), how
// much; CS.sea: a bit for each cell of its map the sea is in or beside (a hollow inland under its level stays dry).
fn seaBit(c: vec2i) -> f32 {
  let n = i32(CS.d.w); if (any(c < vec2i(0)) || any(c >= vec2i(n))) { return 0.0; }
  let i = u32(c.x + n * c.y); return f32((CS.sea[i >> 7u][(i >> 5u) & 3u] >> (i & 31u)) & 1u);
}
fn seaWet(p: vec3f, n: vec3f) -> f32 {
  let up = p.y - CS.b.x;
  if (CS.b.z <= 0.0 || up < -0.5 || up > 2.0 * CS.b.y) { return 0.0; }
  let g = (p.xz - CS.d.xy) * CS.d.z - 0.5; let i = vec2i(floor(g)); let f = g - floor(g);
  let near = mix(mix(seaBit(i), seaBit(i + vec2i(1, 0)), f.x), mix(seaBit(i + vec2i(0, 1)), seaBit(i + vec2i(1, 1)), f.x), f.y);
  if (near <= 0.0) { return 0.0; }
  // (an uneven line, higher where a wave runs up a wall than over flat ground, and runs of it down from the line)
  let line = 0.7 * lyFbmGradient(vec3f(p.x, 0.35 * p.y, p.z) * 1.1, 171, 3, 0.0, 1.0, false).x;
  let high = CS.b.y * mix(0.35, 1.0, smoothstep(0.95, 0.6, n.y)) * (1.0 + line);
  return CS.b.z * near * smoothstep(-0.5, -0.1, up) * (1.0 - smoothstep(0.45, 1.0, up / max(high, 0.01)));
}
// The lit colour of hit h where the sea wets it: darker, the sky in it at a grazing look. The terrain alone.
fn closeWet(lit: vec3f, h: Hit, p: vec3f, rd: vec3f, skyVis: f32) -> vec3f {
  if (h.id != TREE_ID) { return lit; }
  let wet = seaWet(p, h.n);
  return lit * mix(vec3f(1.0), vec3f(0.42, 0.40, 0.36), wet) + P.skyLight.xyz * (0.35 * wet * skyVis * pow(1.0 - clamp(dot(h.n, -rd), 0.0, 1.0), 4.0));
}
// What the pixel's own hit has of them (closeCurve, closeSun, closeCut), worked out by a pass of their own (`closeTiles`, `shadow_rays.rs`): in this one,
// whose program is the largest, they took a fourth of its time. Its image is bound where the other passes have the beams.
fn closeRead(h: Hit, px: vec2i, skyVis: f32) {
  if (h.id < 0) { return; }
  let v = textureLoad(beam, px, 0); closeCurve = (v.x * 255.0 - 128.0) / 127.0; closeCut = vec2f((v.y * 255.0 - 128.0) / 127.0, v.z);
  // (where no map covers it, four tenths of the sun under the open sky, none where no sky comes: a closed place is dark)
  closeSun = closeShare(closeWord(lookAt(h.material, h.id), 0), 0u) * select(v.w * 1.25, 0.4 * skyVis, v.w > 0.9);
}
// The lighting of a pixel. By tiles, not by a triangle over the screen: the same program took a third longer there.
@group(1) @binding(11) var litOut: texture_storage_2d<rgba16float, write>;
@group(1) @binding(12) var keptOut: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn litTiles(@builtin(global_invocation_id) id: vec3u) {
  let position = vec4f(vec2f(id.xy) + 0.5, 0.0, 1.0);
  if (any(position.xy >= P.resolution.xy)) { return; }
  let frame = lit(position);
  textureStore(litOut, id.xy, frame.color); textureStore(keptOut, id.xy, frame.light);
}
fn lit(position: vec4f) -> FrameOut {
  // (jittered within the pixel with TAA)
  let at = position.xy + P.jitter.xy;
  let uv = vec2f(at.x / P.resolution.x, 1.0 - at.y / P.resolution.y);
  let p = (uv * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
  // Ordered dither of the tree's fade (4 × 4 Bayer).
  let bayer = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
  let bp = vec2i(position.xy) & vec2i(3);
  treeDither = (bayer[bp.x + 4 * bp.y] + 0.5) / 16.0;
  // (the view's ray in its own pass, surface & 16384: it asked for its nodes there)
  treeAsks = false; crownFrom = 0.0; crownTo = 0.0;
  surfIn = SV[u32(position.y) * u32(P.resolution.x) + u32(position.x)];
  let rd = normalize(P.forward.xyz + P.fov * (p.x * P.right.xyz + p.y * P.up.xyz));
  var ro = P.eye.xyz; var dir = rd;
  var skip = -1; var skipMat = -1; var maxT = P.farDistance; var fresnel = 0.0; var kind = 0; var glass = 1.0; var glassTint = vec3f(1.0);
  var hit: Hit; var second: Hit; var p0 = vec3f(0.0); var p2 = vec3f(0.0);
  // Beams (12.6): the tree's walk starts where the rays of the tile's 4 corners met nothing (a little
  // before, so that the first cell crossed gives the face).
  var t0 = 0.0;
  
  // Noise of the lighting rays (TAA: a new one every frame, averaged by the history). (B3) Without the TAA, P.jitter.w 2, the same at
  // every frame: nothing averages it, a new one each frame made the fortress' rooms and the 16-bit style's shadows crawl.
  let shift = select(0.0, P.jitter.z * 5.588238, P.jitter.w < 1.5);
  var noise = select(vec2f(0.5, 0.0), vec2f(ign(position.xy + shift), ign(position.xy + vec2f(47.0, 17.0) + shift)), P.jitter.w > 0.0);
  var sunVis = 1.0; var skyVis = 1.0; var lightVis = 1.0; var picked = -1;
  var cached = vec4f(-1.0); var reused = false; var baked = false; var bakedSun = -1.0; var skyKept = false; var nearAo = -1.0; var gridSky = -1.0;
  var worldSky = -1.0; var gridTorch = 0.0; var mapSun = -1.0; var localAo = 1.0; var bounce = vec3f(0.0);
  // (O.1: this pixel is in a body's prism: its sun is the map's and its ray's against the bodies, the least of them)
  var bodyRay = false;
  // Rounds of lighting rays (sun, sky, light) and the sum of the rounds before the last.
  var rounds = 1; var round = 0; var acc = vec3f(0.0);
  // One trace call site, in rounds: 0 the view ray, 1 the mirror's or the view through water, then the
  // lighting of the view's hit: 2 the sun's (moon's) shadow, 3 the sky light, 4 the shadow of the
  // strongest point light. A lighting stage is skipped where it cannot change the colour.
  var stage = 0; var leafTries = 0; var leaned = false; var leanedAt = 0.0;
  // (the view's rays: each level of cells as if that much nearer, P.treeWrap.w voxels, as the selection; a lighting ray sets its own)
  if ((P.treeFlags & 512) != 0) { crownFrom = 100.0 * f32((P.treeFlags >> 16u) & 255); crownTo = 100.0 * f32((P.treeFlags >> 24u) & 127); }
  rayBias = -f32(P.treeWrap.w);
  loop {
    // (surface & 16384: the view's hit read from its pass, its leaves, smooth and surface normals worked out there; the rays after it here)
    var h: Hit;
    if (stage == 0) { h = viewHit(vec2i(position.xy)); } else { h = trace(ro, dir, skip, skipMat, maxT, t0); }
    // (a leaf's cell the wind hides: the ray goes on behind it, a few times at most)
    leafAxis = -1;
    if (stage == 1 && leafTries < 8 && h.id == TREE_ID) { let gone = leafGone(h, ro, dir); if (gone.x >= 0.0) { t0 = gone.x; leafAxis = i32(gone.y); leafTries += 1; continue; } }
    if (stage == 1 && kind != 3 && h.id >= 0 && h.id != TREE_ID && P.smoothOn > 0) { h.n = smoothNormal(h); }
    
    var next = 2;
    if (stage == 0) {
      hit = h; p0 = ro + dir * h.t;
      // (a leaf the wind has moved, P.wind.w how far they lean: lit where it stood, on its cell, or its shade would come and go as it moves)
      if (P.wind.w > 0.0) {
        if (h.id == TREE_ID && h.t < P.wind.w) {
          let k = u32(hitLevel(h)); let lo = 0.01 * (vec3f(((h.voxel >> vec3u(k)) << vec3u(k)) - P.treeEye.xyz) - P.treeEyeFrac.xyz);
          let stood = clamp(dir * h.t, lo, lo + 0.01 * f32(1u << k)); leaned = distance(stood, dir * h.t) > 0.002; p0 = ro + stood;
          // (its distance as the TAA is told it: 0.6 % more for one of those that sway the less)
          leanedAt = h.t * select(1.0, 1.006, (u32(P.entries[h.material].w) & 131072u) != 0u);
        }
      }
      viewSteps = treeSteps;
      // (the light grids, P.skyGridLo.w > 0: their sky and torches near the surface, filtered)
      if (P.skyGridLo.w > 0.0 && h.id >= 0) { let g = gridLight(p0, h.n); gridSky = g.x; gridTorch = g.y; }
      if (h.id < 0 || (P.view >= 3 && P.view != 7)) { break; }
      if (h.material == 11) { kind = 1; ro = p0 + h.n * 0.002; dir = reflect(dir, h.n); skip = h.id; maxT = 30.0; t0 = 0.0; rayBias = max(0.0, hit.t * 100.0 - f32(P.treeWrap.w)); stage = 1; treeAsks = false; crownFrom = 0.0; crownTo = 0.0; continue; }
      if (h.material == 10) { kind = 2; fresnel = 0.08 + 0.32 * pow(1.0 - abs(dot(dir, h.n)), 4.0); ro = p0 + dir * 0.003; skip = h.id; skipMat = 10; maxT = 12.0; t0 = 0.0; rayBias = max(0.0, hit.t * 100.0 - f32(P.treeWrap.w)); stage = 1; treeAsks = false; crownFrom = 0.0; crownTo = 0.0; continue; }
      // (a transparent look, phase 20.2, options.transparency: the view goes on through the cells of its entry, one layer, and
      // what it meets behind is seen through its tint)
      if (P.looksOn.y > 0.0) {
        let gl = lookAt(h.material, h.id); let gp = lookPart(gl, 1);
        if (gp.z < 0.999) {
          kind = 3; glass = gp.z; glassTint = lookPart(gl, 2).xyz;
          fresnel = 0.04 + 0.96 * pow(1.0 - abs(dot(dir, h.n)), 5.0);
          ro = p0 + dir * 0.003; skipMat = h.material;
          // Start behind-glass LOD from total optical distance (`hit.t * 100 + t`), not `t = 0`, so distant
          // skyscraper windows don't descend to 1 cm bricks behind the pane.
          maxT = min(P.farDistance, max(60.0, hit.t * 1.5));
          rayBias = max(0.0, hit.t * 100.0 - f32(P.treeWrap.w));
          rayDetail = 1.5; rayGrow = 1.5; t0 = 0.0; stage = 1; treeAsks = false; continue;
        }
      }
      // (a polished look of an object, phase 26.3: roughness under P.extras.x; its reflected ray on the mirror's path, 30 m)
      if (h.id != TREE_ID && lookPart(lookAt(h.material, h.id), 1).x < P.extras.x) { kind = 4; ro = p0 + h.n * 0.002; dir = reflect(dir, h.n); skip = h.id; maxT = 30.0; t0 = 0.0; rayBias = max(0.0, hit.t * 100.0 - f32(P.treeWrap.w)); stage = 1; treeAsks = false; crownFrom = 0.0; crownTo = 0.0; continue; }
    } else if (stage == 1) {
      second = h; p2 = ro + dir * h.t;
    } else if (stage == 2) {
      sunVis = select(1.0, 0.0, h.id >= 0); next = 3; anyHit = false; if (bodyRay) { skip = -1; bodyRays = 0; }
    } else if (stage == 3) {
      skyVis = select(1.0, smoothstep(0.3 * maxT, maxT, h.t), h.id >= 0);
      // A single axial ray through a small object only covers part of the sky cone.
      // Estimate the uncovered fraction from its angular diameter. Keep contact,
      // large roofs and terrain occlusion, including any baked near occlusion below.
      if (P.jitter.w > 1.5 && h.id >= 0 && h.id != TREE_ID) {
        let span = 0.01 * length(obj(1, h.id).xyz);
        let radius = max(0.01, 0.5 * span);
        let rho = h.t / radius;
        let open = rho * rho / (rho * rho + 0.5);
        skyVis = max(skyVis, open * (1.0 - smoothstep(0.75, 1.75, span)));
        if (hit.id != TREE_ID && P.skyGridLo.w <= 0.0 && nearAo < 0.0) {
          skyVis = max(skyVis, lateralSky(h.t, abs(hit.n.y)));
        }
      }
      // (with the near occlusion baked: the ray started past its range, and one starting in matter is hidden too: counted
      // as open there, the occlusion's few rays missed the pixel's own, caves 40 % of pixels too light)
      if (nearAo >= 0.0) { skyVis = nearAo * select(skyVis, 0.0, h.id == TREE_ID && h.t < t0 + 0.02); }
      next = 4;
    } else {
      lightVis = select(1.0, 0.0, h.id >= 0); next = 5;
    }
    // Lighting cache: a pixel traces its lighting rays one frame in P.prevEye.w (2 or 4: tiles of 8 x 8 in
    // a checkerboard or 2 x 2 pattern, whole tiles so that a GPU wave traces together or not at all), or
    // when nothing is cached for its point; otherwise the visibilities of the previous frames at its
    // point (the lighting rays cost 2 to 3 times the view).
    // (a moving object, texel 3.w < 0: nothing cached for its points, the cache and the TAA assume a still world)
    let moving = hit.id >= 0 && hit.id != TREE_ID && obj(3, hit.id).w < 0.0;
    // (no TAA history on a moving object to average its lighting rays' noise: the same directions for all its pixels, its
    // soft shadows were speckled while it fell; four of them averaged, one alone hatched its curved faces, the sky seen
    // or not from one voxel step to the next, until it came to rest)
    if (moving && stage == 0) { noise = vec2f(0.5, 0.0); rounds = 4; }
    // Baked lighting (P.bake.x > 0: beyond that distance): the sun and the sky of the hit's block of 2³, no rays of theirs.
    // Nearer (P.bake.w > 0), only a block whose sun rays were all blocked: in shadow, no sun ray; lit or in part, the ray
    // traced (read everywhere near, the blocks' values showed node by node under a grazing sun).
    // (not in the shadow of a moving object: the bake does not see it move)
    if (stage == 0 && kind == 0 && P.bake.x > 0.0 && (hit.t > P.bake.x || P.bake.w > 0.0) && hit.id == TREE_ID && (hit.info & (3 << 28u)) == (3 << 28u) && !moverShade(p0)) {
      let bq = ((hit.voxel >> vec3u(u32(hitLevel(hit)))) & vec3i(15)) >> vec3u(1u); let blk = u32(bq.x + 8 * bq.y + 64 * bq.z);
      let bw = (lightBake[u32(hitBrick(hit) - 1) * 256u + (blk >> 1u)] >> (16u * (blk & 1u))) & 0xffffu;
      let far = hit.t > P.bake.x;
      // (P.bake.y > 0: its sky too; else only the sun, the sky's rays and the cache as for any pixel)
      // (P.bake.y < 0: its sky byte is the occlusion within its near range, P.bake.w bit 1 to read it)
      if (bw != 0xffffu && P.bake.y < 0.0 && (i32(P.bake.w) & 2) != 0) { nearAo = f32(bw >> 8u) / 254.0; }
      if (bw != 0xffffu && (far || ((bw & 0xffu) == 0u && (i32(P.bake.w) & 1) != 0))) { bakedSun = f32(bw & 0xffu) / 254.0; sunVis = bakedSun; if (far && P.bake.y > 0.0) { skyVis = f32(bw >> 8u) / 254.0; baked = true; } }
    }
    // The world's sky (P.bake.w bit 4): the visibility of the sky of the hit's block of 2³, computed with the world (no sky ray,
    // nothing from the cache for it); a block closed to the sky has no sun either (no ray, no cache: a cave's dark is right at
    // once). A node not computed yet traces its rays as before (without the floor: dark).
    // (P.bake.w bit 32: no floor of the sky light nor least light, the share of the sky each point sees stands for them, its block's
    // or its ray's: with a floor, the nodes not computed yet were grey squares in a dark cave)
    if (stage == 0 && (i32(P.bake.w) & 36) == 36) { ambient = 0.0; }
    let occlusion = (i32(P.bake.w) & 128) != 0;
    if (stage == 0 && kind == 0 && (i32(P.bake.w) & 4) != 0 && hit.id == TREE_ID && (gridSky < 0.0 || occlusion)) {
      var known = -1.0;
      if ((hit.info & (3 << 28u)) == (3 << 28u)) {
        let k = u32(hitLevel(hit)); let row = u32(hitBrick(hit) - 1);
        let bq = ((hit.voxel >> vec3u(k)) & vec3i(15)) >> vec3u(1u); let blk = u32(bq.x + 8 * bq.y + 64 * bq.z);
        let bw = (lightBake[row * 256u + (blk >> 1u)] >> (16u * (blk & 1u))) & 0xffffu;
        if (bw != 0xffffu) { known = pow(f32(bw >> 8u) / 254.0, 2.0); }
        // (P.bake.w bit 64: interpolated between the centres of the 8 blocks around the point, within its node, those without
        // matter's surface left out, the point's own too: constant per block, the sky showed steps of 2³ cells once the floor was
        // gone, and cells of a block without a value of its own, thin lit outlines)
        if ((i32(P.bake.w) & 64) != 0) {
          let pv = vec3f(P.treeEye.xyz - ((hit.voxel >> vec3u(k + 4u)) << vec3u(k + 4u))) + P.treeEyeFrac.xyz + (p0 - P.eye.xyz) * 100.0;
          let lp = pv / f32(2u << k) - 0.5; let b0 = vec3i(floor(lp)); let f = lp - vec3f(b0);
          var sum = 0.0; var weight = 0.0;
          for (var i = 0; i < 8; i++) {
            let o = vec3i(i & 1, (i >> 1) & 1, i >> 2); let c = clamp(b0 + o, vec3i(0), vec3i(7)); let b = u32(c.x + 8 * c.y + 64 * c.z);
            let w = (lightBake[row * 256u + (b >> 1u)] >> (16u * (b & 1u))) & 0xffffu;
            let g = mix(1.0 - f, f, vec3f(o)); let wt = g.x * g.y * g.z;
            if (w != 0xffffu) { sum += wt * pow(f32(w >> 8u) / 254.0, 2.0); weight += wt; }
          }
          if (weight > 0.001) { known = sum / weight; }
        }
      }
      // (the local occlusion: kept for the grids' light below; not known yet, none)
      if (occlusion) { if (known >= 0.0) { localAo = known; } }
      else if (known >= 0.0) { worldSky = known; if (known <= 0.0) { bakedSun = 0.0; sunVis = 0.0; baked = true; } }
      // (without the floor, what is not known yet is dark, never lit: no sky ray, the sun as usual)
      else if ((i32(P.bake.w) & 32) != 0) { worldSky = 0.0; }
    }
    // The light grid where it covers the point: its sky as the world's (no sky ray), no floor nor least light (a closed cave is
    // black), no sun where no sky reaches (no ray), and never the screen's cache (its sun lit the edges of cave walls).
    // The sun's shadow map where it covers the point: its sun read, no ray.
    // (a transparent or polished look too, at its second ray, phase 31: its sun and sky traced from a noise per pixel, half their sky rays
    // stopped by the roof, a checkerboard over a car's windows and all that is seen through them, averaged only by a history)
    let surface = (stage == 0 && kind == 0) || (stage == 1 && kind >= 3);
    // ((B3) without the TAA, the maps' taps unturned: their soft edges smooth, not a stipple; the fine map met at one line)
    if (surface) { mapSun = sunMapVis(p0, hit.n, select(noise.x, 0.5, P.jitter.w > 1.5)); }
    if (surface && gridSky >= 0.0) {
      // (times the local occlusion: corners, the foot of rocks, hollows darker; near, the contact occlusion of the cells, phase 26.6)
      localAo *= gridOcclusion(p0, hit.n) * contactAo(hit);
      worldSky = gridSky * localAo; gridTorch *= localAo; ambient = 0.0;
      // (the sun's bounce, phase 26.4, as the torches: times the local occlusion)
      bounce = gridBounce(p0, hit.n) * localAo;
      // (no sky, no sun: only where no sun's map covers the point; the coarse grid's cells of 1,28 m cut the sun in black steps
      // where the map knew it shone)
      if (gridSky <= 0.0 && mapSun < 0.0) { bakedSun = 0.0; sunVis = 0.0; baked = true; }
    }
    // (near the eye, where an actor's or a moving body's shadow can fall (bodyShade, the same on every frame): its ray to the sun instead of the
    // map, whose texels of 9 cm drew a body's shadow in stairs, phase 30. Not on what moves: four
    // rays per pixel there, +7 ms)
    // (O.1: the map kept, and the ray against the bodies; wherever a body out of the maps can shadow the point, however far from the eye: its
    // shadow whole, the planner lists only bodies near the eye)
    if (stage == 0 && kind == 0 && !moving && mapSun >= 0.0 && bodyShade(p0)) { bodyRay = true; }
    // (a block with the world's sky: its sun traced at every frame, not from the screen's cache (P.bake.w bit 8: from it), the
    // cache's borrowed and reprojected values were the white veil of caves)
    if (stage < 2 && (kind == 0 || kind == 3) && !moving && !baked && gridSky < 0.0 && (worldSky < 0.0 || (i32(P.bake.w) & 8) != 0)) {
      cached = cachedLight(p0, hit.n);
      // (the tiles' grid moves every frame: fixed tiles refreshed in turn showed as a slow wave of squares)
      let q = (vec2i(position.xy) + vec2i(i32(P.moverInfo.z), i32(P.moverInfo.w))) >> vec2u(5u); let rate = i32(P.prevEye.w);
      let mine = select((q.x & 1) + 2 * (q.y & 1), (q.x + q.y) & 1, rate == 2);
      // (lightDebug 2 only: never traces where it can reuse; 3, the baked lighting's view, traces as usual)
      if (cached.w > -0.75 && (mine != i32(P.prevUp.w) || (P.extra.z > 1.5 && P.extra.z < 2.5))) {
        sunVis = select(cached.x, bakedSun, bakedSun >= 0.0); skyVis = cached.y; lightVis = cached.z; reused = true;
        if (P.extra.x > 0.0) { picked = strongestLight(p0, hit.n); }
        break;
      }
      // (nothing cached for its point, the cache on: uncovered by the motion, no TAA history either; 3 rounds, one
      // ray each left trails of black pixels behind a trunk passing in front of a shadow)
      if (stage == 0 && cached.w > -1.5 && cached.w < -0.75 && P.prevEye.w > 1.5) { rounds = 3; }
      else if (stage == 0 && mapSun < 0.0 && cached.w < -0.75 && P.jitter.w < 1.5) { rounds = 2; }
      // (P.image.w: the sky traced again 4 times less often than the sun, at one of its turns in 4 by 2 × 2 groups of tiles:
      // it changes with the edits only, not with the sun; its own cached value meanwhile)
      skyKept = P.image.w > 0.0 && rate == 4 && cacheOwn.w >= 0.0 && ((q.x >> 1) & 1) + 2 * ((q.y >> 1) & 1) != ((P.treeFrame >> 2) & 3);
    }
    // The next lighting ray, from the view's hit: a cell above its surface (cells of the lighting rays
    // are coarser), never asking for nodes.
    // (a moving object does not shadow itself: one direction for its rays, its coarse cells made black stairs along
    // a falling trunk)
    // (nor does a cloth: its object stands where it would hang rigid, for the rays alone)
    treeAsks = false; crownFrom = 0.0; crownTo = 0.0; skip = select(-1, hit.id, moving || (SKINS && hit.id != TREE_ID && hitBrick(hit) == 0xfffffe)); skipMat = -1;
    let n = hit.n;
    // (P.extra.w: the sky rays' cells over the view's, + 1000 × the distance (m) within which the lighting rays start
    // at the view's cells and lift by one of them: started 2 or 3 times coarser, they left an edge's pixels outside its
    // shadow, a flickering white rim, and drew cave walls' shadows in dark steps)
    // (from that distance to twice it, they go over to cells rayDetail times the view's: switched at once, the shadows
    // showed a seam there, fine on one side, wider and blockier on the other)
    let fineRange = floor(P.extra.w / 1000.0); let skyMul = P.extra.w - fineRange * 1000.0;
    let coarse = select(1.0, clamp(hit.t / max(fineRange, 1e-3) - 1.0, 0.0, 1.0), fineRange > 0.0);
    // (P.lighting.y: shadowGrow + 10 × the percentage of shadowGraze) Grazing the surface (the sun low over the ground), the
    // sun's ray grows its cells less: at 4 times, the coarse bumps of the relief it skims shadowed the ground in blotches.
    let graze = floor(P.lighting.y / 10.0) / 100.0; let grow = max(1.0, P.lighting.y - floor(P.lighting.y / 10.0) * 10.0);
    let sunGrow = select(grow, 1.0 + (grow - 1.0) * clamp(dot(hit.n, P.sunDir.xyz) / max(graze, 1e-3), 0.0, 1.0), graze > 0.0);
    // (the hit's distance less the reach of the finest cells, P.treeWrap.w, as the view's cell was chosen)
    let hitLod = max(0.0, hit.t * 100.0 - f32(P.treeWrap.w));
    rayBias = hitLod * mix(1.0, P.lighting.z, coarse) / P.lighting.z; rayDetail = P.lighting.z; rayGrow = grow;
    // (a character's skin (its brick's mark, skin_draw.wgsl) bends over its rigid parts, which cast its shadows: a little under them at a joint, its
    // rays leave from over them and pass the first centimetres; what is nearer shades it by the contact shadows)
    let skin = SKINS && hit.id != TREE_ID && hitBrick(hit) >= 0xfffffe;
    let lift = max(hit.cell, hitLod * 0.01 * P.treeDetail * mix(1.0, rayDetail, coarse)) + select(0.0, 0.015, skin);
    let lro = p0 - rd * 0.002 + n * lift;
    t0 = lift * 0.5; objT0 = select(t0, 0.05, skin); pastSheets = true;
    var issued = false;
    // (P.prevEye.w 1: the bodies' shadow in the sun and the strongest lamp's, traced by their own pass, `shadeRays`)
    let apart = kind == 0 && P.prevEye.w > 0.5 && P.prevEye.w < 1.5; let raysApart = select(vec4f(1.0), textureLoad(lightCache, vec2i(position.xy), 0), apart);
    loop {
      if (next == 2 && mapSun >= 0.0 && bakedSun < 0.0 && (!bodyRay || apart)) { sunVis = select(mapSun, raysApart.x, bodyRay); next = 3; }
      if (next == 2) {
        if (!baked && bakedSun < 0.0 && P.sunDir.w > 0.0 && hit.t < P.lighting.w && dot(n, P.sunDir.xyz) > 0.0 && dot(P.sunColor.xyz, vec3f(1.0)) > 0.01) {
          // Beyond the map a point sun projects distant voxel steps onto the receiver.
          // Sample a narrow fixed disc without temporal accumulation. Keep the original
          // disc with temporal accumulation and the crisp contact ray inside the map.
          let disc = select(0.00035, 0.00018, mapSun < 0.0);
          let spread = select(disc * noise.x, select(0.000008 * noise.x, 0.0, mapSun >= 0.0), P.jitter.w > 1.5);
          ro = lro; dir = around(P.sunDir.xyz, 1.0 - spread, 6.2831853 * noise.y); maxT = P.sunDir.w; skipMat = select(-1, -2, P.looksOn.w > 0.0); rayDetail = P.lighting.z; rayBias = hitLod * mix(1.0, rayDetail, coarse) / rayDetail; rayGrow = sunGrow; t0 = lift * 0.5; if (bodyRay) { skip = TREE_ID; bodyRays = 1; } stage = 2; anyHit = true; issued = true; break;
        }
        next = 3;
      }
      if (next == 3 && skyKept) { skyVis = cacheOwn.y; next = 4; }
      if (next == 3 && worldSky >= 0.0) { next = 4; }
      if (next == 3) {
        if (!baked && P.skyLight.w > 0.0 && (sunVis < 1.0 || dot(n, P.sunDir.xyz) <= 0.05 || P.sunColor.w < 0.1) && dot(P.skyLight.xyz, vec3f(1.0)) > 0.03) {
          // Toward the sky around the normal bent up (a cone of 60°, one direction per frame and pixel). (B3) Without the TAA, along the
          // cone's axis: one direction per pixel and no history to average them drew the shade under the fortress' walls as a stipple of
          // lit and dark pixels (a shadow's light is all sky); along its axis, the sky seen or not changes with the surface, not the pixel.
          ro = lro; dir = around(normalize(n + vec3f(0.0, 1.0, 0.0) * 1.01), 1.0 - 0.5 * select(noise.x, 0.0, P.jitter.w > 1.5), 6.2831853 * noise.y); maxT = select(P.skyLight.w, P.bake.y, (i32(P.bake.w) & 4) != 0); skipMat = select(-1, -2, P.looksOn.w > 0.0); rayDetail = P.lighting.z * skyMul; rayBias = hitLod * mix(1.0, rayDetail, coarse) / rayDetail; rayGrow = max(1.0, P.image.z); t0 = select(lift * 0.5, max(-P.bake.y, 4.0 * hit.cell), nearAo >= 0.0); stage = 3; issued = true; break;
        }
        next = 4;
      }
      if (next == 4 && P.extra.x > 0.0) {
        picked = strongestLight(p0, n);
        if (picked >= 0 && apart) { lightVis = raysApart.y; }
        else if (picked >= 0) {
          // (light-giving matter does not cast shadows: the torch's head)
          let aim = P.lightPos[picked].xyz + (vec3f(noise, fract(noise.x + noise.y)) - 0.5) * 0.04;
          ro = lro; dir = normalize(aim - lro); maxT = max(0.0, distance(aim, lro) - 0.08); skipMat = 13; t0 = lift * 0.5; stage = 4; issued = true; break;
        }
      }
      // A round is over: the next one with other directions (R2 sequence).
      if (round + 1 >= rounds) { break; }
      acc += vec3f(sunVis, skyVis, lightVis); round++; sunVis = 1.0; skyVis = 1.0; lightVis = 1.0;
      noise = fract(noise + vec2f(0.7548777, 0.5698403)); next = 2;
    }
    if (issued) { continue; }
    break;
  }
  if (round > 0) { let a = (acc + vec3f(sunVis, skyVis, lightVis)) / f32(round + 1); sunVis = a.x; skyVis = a.y; lightVis = a.z; }
  // (the world's sky as the pixel's own, cached with it; in full sun the sky counts as open, as where its rays are traced: they
  // are not there)
  if (worldSky >= 0.0) { skyVis = sunlitSky(worldSky, sunVis, dot(hit.n, P.sunDir.xyz), P.sunColor.w); }
  // (traced again: averaged with what was cached, less noise once the TAA has its share)
  // (P.fogColor.w modulo 10: the share of what was traced again; >= 100: the cache keeps the pixel's own value)
  let blend = P.fogColor.w % 10.0; let ownKept = P.fogColor.w >= 100.0;
  // What the cache keeps: the pixel's own value (traced, or the one it had, reprojected), never the average of its
  // neighbours that it shows: written back each frame, that average spread over the frames like a blur growing without
  // end, and thin shadows (a trunk's, a branch's) faded out of it. A value borrowed from a neighbour is not kept.
  var kept = vec3f(sunVis, skyVis, lightVis); var keep = true;
  if (reused) { keep = cacheOwn.w >= 0.0; kept = cacheOwn.xyz; }
  else if (cached.w >= 0.0) { kept = mix(select(cached.xyz, cacheOwn.xyz, cacheOwn.w >= 0.0), kept, blend); }
  if (!reused && cached.w >= 0.0) {
    // (shown: the pixel's new value as one of the values averaged around it; shown at its share of the blend, one lucky
    // ray to the sky lit a pixel in a dark crater for a frame, white specks)
    if (ownKept) { let others = cacheSum - select(vec4f(0.0), vec4f(cacheOwn.xyz, 1.0), cacheOwn.w >= 0.0); let shown = (others.xyz + kept) / (others.w + 1.0); sunVis = shown.x; skyVis = shown.y; lightVis = shown.z; }
    else { sunVis = mix(cached.x, sunVis, blend); skyVis = mix(cached.y, skyVis, blend); lightVis = mix(cached.z, lightVis, blend); }
  }
  if (!ownKept) { kept = vec3f(sunVis, skyVis, lightVis); keep = true; }
  // (the cascades chained once per pixel, out of the loop: called in sunMapVis, inside it, the ray pass took 1,1 ms more)
  if (bakedSun >= 0.0) { sunVis = bakedSun; } else if (mapSun >= 0.0) { let ms = sunWorld(p0, hit.n, mapSun * sunChain(p0)); sunVis = select(ms, min(ms, sunVis), bodyRay); }
  if (worldSky >= 0.0) { skyVis = sunlitSky(worldSky, sunVis, dot(hit.n, P.sunDir.xyz), P.sunColor.w); }
  // (the characters' skins, once per pixel after the loop)
  if (SKINS && P.grids.y > 0.0 && hit.id >= 0 && sunVis > 0.0 && dot(hit.n, P.sunDir.xyz) > 0.0) { sunVis *= skinShade(p0, hit.n, noise.x); }
  // (the clouds' shadow, phase 32.2: once per pixel, after the loop, where the sun gets through)
  if (P.clouds.w > 0.0 && hit.id >= 0 && sunVis > 0.0 && P.fogEnd > 0.0) { sunVis *= cloudSun(p0).x; }
  // (phase 42.7: the contact shadows, once per pixel after the loop, the view's own hit only: not through a mirror, the water or a pane)
  if (kind == 0 && hit.id >= 0 && sunVis > 0.0 && dot(hit.n, P.sunDir.xyz) > 0.0) { sunVis *= contactShadow(p0, hit.n, hit.t, noise.x); }
  if (MATTERS) { closeRead(hit, vec2i(position.xy), skyVis); }
  surfOn = true; var result = shade(hit, p0, rd, sunVis, skyVis, lightVis, picked); surfOn = false;
  if (MATTERS) { result = closeWet(result, hit, p0, rd, skyVis); }
  // Wet ground under the open sky (phase 32.3): darker, the sky in it at a grazing look; on flat ground where the relief of a low noise holds water, once
  // it has rained long enough, puddles: the sky mirrored. Read here, out of the loop.
  if (P.wet.x > 0.0 && hit.id >= 0 && skyVis > 0.0 && hit.n.y > -0.15) {
    let w = P.wet.x * clamp(skyVis * 1.5, 0.0, 1.0) * clamp(hit.n.y * 2.0 + 0.3, 0.0, 1.0);
    let nv = clamp(dot(hit.n, -rd), 0.0, 1.0);
    let graze = pow(1.0 - nv, 4.0);
    result = result * (1.0 - P.wet.y * w) + P.skyLight.xyz * (P.wet.z * graze * w);
    let q = p0.xz;
    // (gone with distance, as many times its size: at a grazing look a far one is only a pale patch, its edge in the cells of a coarse node)
    // (read only on ground flat enough to hold water)
    var puddle = 0.0;
    if (hit.n.y > 0.94) { puddle = puddleAt(q) * smoothstep(0.94, 0.99, hit.n.y) * clamp(skyVis * 1.5, 0.0, 1.0) * (1.0 - smoothstep(40.0, 180.0, length(p0 - P.eye.xyz) * P.snowCover.z)); }
    if (puddle > 0.0) {
      // Water: dark seen from above, the sky at a grazing look (a pale flat grey over the grass at any angle, before), rings where the drops fall.
      var up = vec3f(hit.n.x * 0.06, 1.0, hit.n.z * 0.06);
      if (P.frontRain.w > 0.0) {
        let g = q * 1.9; let cell = floor(g);
        let seed = hash3(vec3f(cell.x, 0.0, cell.y));
        // (a frequency in thousandths: a whole number of rings in the 1 000 s its time wraps at, session 70)
        let age = fract(P.precipSky.w * (0.9 + floor(500.0 * seed + 0.5) / 1000.0) + seed * 7.0);
        let off = fract(g) - 0.5 - (vec2f(seed, fract(seed * 7.13)) - 0.5) * 0.3;
        let r = length(off) + 1e-3;
        up += vec3f(off.x, 0.0, off.y) / r * sin((r - age * 0.4) * 22.0) * (1.0 - age) * (1.0 - smoothstep(0.03, 0.12, abs(r - age * 0.4))) * 0.7 * min(P.frontRain.w * 1.6, 1.0);
      }
      up = normalize(up);
      let f = 0.03 + 0.97 * pow(1.0 - clamp(dot(up, -rd), 0.0, 1.0), 5.0);
      let rv = reflect(rd, up);
      result = mix(result, mix(result * 0.55, skyColor(rv) + flashMirror(p0, rv), f), puddle);
    }
  }
  // (the light grid's torches, the colour of a torch, falling off as the square of what is left of their light)
  if (gridTorch > 0.0 && hit.id >= 0) { result += lookColor(lookAt(hit.material, hit.id)) * torchTint() * gridTorch * gridTorch; }
  if (hit.id >= 0) { result += lookColor(lookAt(hit.material, hit.id)) * bounce; }
  // (what the second ray met, shaded once for every kind: the mirror's and a polished look's in full sun, the others in the view's)
  var met = vec3f(0.0);
  if (kind > 0) { met = shade(second, p2, dir, select(sunVis, 1.0, kind == 1 || kind == 4), skyVis, 1.0, -1); }
  if (kind == 1) { result = mix(result, met, 0.94); }
  if (kind == 2) { let depth = clamp(second.t, 0.0, 0.7); result = mix(mix(met * vec3f(0.55, 0.86, 0.91), result, 0.25 + depth * 0.55), vec3f(0.3, 0.38, 0.42) * (0.1 + 0.9 * skyVis) * P.daylight, fresnel); }
  // (through a transparent look: what is behind, tinted, under the surface as opaque as it is, and the sky it reflects)
  if (kind == 3) { result = mix(met * glassTint, result, glass) + skyColor(reflect(rd, hit.n)) * fresnel * (0.1 + 0.9 * skyVis); }
  // (a polished look, phase 26.3: what its reflected ray met in place of the sky its specular took, by Fresnel times what is left of
  // its polish, nothing at the limit (no jump there); where the ray met nothing, the sky as before)
  if (kind == 4 && second.id >= 0) {
    let look = lookAt(hit.material, hit.id); let lp = lookPart(look, 1);
    let w = envBrdf(mix(vec3f(0.04), lookColor(look), lp.y), lp.x, max(dot(hit.n, -rd), 1e-3)) * (1.0 - lp.x / P.extras.x);
    result += w * (met - mix(skyColor(dir), P.skyLight.xyz, lp.x * lp.x) * skyVis);
  }
  // Tracers: closest approach between the view ray and each bullet segment of this frame.
  for (var i = 0; i < 16; i++) {
    if (i >= P.bulletCount) { break; }
    let a = P.bulletA[i].xyz; let s = P.bulletB[i].xyz - a; let len = max(length(s), 1e-5); let d = s / len; let w = P.eye.xyz - a;
    let b = dot(rd, d); let den = max(1.0 - b * b, 1e-6); let t = (b * dot(d, w) - dot(rd, w)) / den; let u = clamp(dot(d, w) + b * t, 0.0, len);
    let q = P.eye.xyz + rd * t - (a + d * u); let r = 0.006 + 0.004 * u / len;
    if (t > 0.0 && t < hit.t && dot(q, q) < r * r) { result = mix(vec3f(1.0, 0.35, 0.05), vec3f(2.4, 1.4, 0.5), u / len); }
  }
  // (the sky of an outdoor scene: its own fog at the horizon, only the height fog over it: atmosphere's t < 0)
  result = atmosphere(result, rd, select(-1.0, hit.t, hit.id >= 0 || P.fogEnd <= 0.0));
  var frame: FrameOut;
  // Linear colour and the distance of the hit (TAA, distance blur); the post pass maps it to the
  // screen. Diagnostic views (3 and more): the screen colour, shown as is.
  // (a moving object: a negative distance: its history reprojected as if it stood still trailed behind it with dark pixels from
  // its stale lighting; the TAA takes its history through its motion, below, a grain as it is)
  // 3.y is motion since the last draw. Keep it independent of the four lighting samples requested by a negative 3.w.
  let movingHit = hit.id >= 0 && hit.id != TREE_ID && (obj(3, hit.id).y > 0.0 || obj(3, hit.id).w < 0.0);
  frame.color = vec4f(max(result, vec3f(0.0)), select(select(hit.t, -hit.t, movingHit || leaned), 65000.0, hit.id < 0));
  frame.light = vec4f(kept, select(-1.0, hit.t, hit.id >= 0 && (kind == 0 || kind == 3) && (P.view < 3 || P.view == 7) && !movingHit && keep));
  // (for the TAA, in the cache's target, unused for such a pixel: which object, its distance (a grain drawn over it has another), -2. Its
  // motion worked out here, for the moving pixels alone, cost the ray pass 0,2 to 0,5 ms everywhere, a branch flattened)
  if (movingHit && P.view < 3) { frame.light = vec4f(f32(hit.id & 255), f32(hit.id >> 8u), hit.t, -2.0); }
  // (a leaf moved by the wind keeps its light for the cache, its distance there; one that has none says so)
  if (leaned && P.view < 3) { if (frame.light.w < 0.0) { frame.light = vec4f(-1.0, 0.0, leanedAt, -2.0); } else { frame.light.w = leanedAt; } }
  // (options.lightDebug 1: the cache, red reused, green cached)
  if (P.extra.z > 0.0 && P.extra.z < 1.5) { frame.color = vec4f(select(0.0, 1.0, reused), select(0.0, 1.0, cached.w >= 0.0), 0.2, frame.color.w); }
  // (options.lightDebug 3: the lighting, red the sun, green the sky, blue where the baked one is read)
  if (P.extra.z > 2.5) { frame.color = vec4f(sunVis, skyVis, select(0.0, 1.0, baked || worldSky >= 0.0), frame.color.w); }
  if (P.view >= 3) { frame.color = vec4f(pow(max(result, vec3f(0.0)), vec3f(0.4545)) * (1.0 - 0.18 * dot(uv - 0.5, uv - 0.5)), 1.0); }
  // View 5: steps of the tree's walk (blue few, green ~100, red 200 and more).
  if (P.view == 5) { let s = clamp(f32(treeSteps) / 200.0, 0.0, 1.0); frame.color = vec4f(smoothstep(0.35, 0.8, s), 1.0 - abs(s - 0.5) * 2.0, 1.0 - smoothstep(0.0, 0.45, s), 1.0); }
  // View 6: the same count, exact (red: low byte, green: high byte), read back by snapshot.html.
  // View 7: the steps of the lighting rays alone (the frame drawn as usual, its cache kept), read back the same way.
  if (P.view == 7) { let n = min(treeSteps - viewSteps, 65535); frame.color = vec4f(f32(n & 255) / 255.0, f32(n >> 8u) / 255.0, 0.0, 1.0); }
  if (P.view == 6 || (STEP_KINDS && P.view >= 20)) { let n = min(treeSteps, 65535); frame.color = vec4f(f32(n & 255) / 255.0, f32(n >> 8u) / 255.0, select(0.0, f32(kindSteps) / f32(max(treeSteps, 1)) * select(1.0, 0.125, P.view >= 30 && P.view < 40), STEP_KINDS && P.view >= 20), 1.0); }
  // View 9: how far the first hit is, exact (0.1 mm: red its low byte, blue its high one; all white: none).
  if (P.view == 9) { let n = select(u32(min(hit.t, 1600.0) * 1e4), 0xffffffu, hit.id < 0); frame.color = vec4f(vec3f(vec3u(n, n >> 8u, n >> 16u) & vec3u(255u)) / 255.0, 1.0); }
  // Depth of the first hit in the particle pass's projection (WebGPU: 0 near … 1 far).
  
  return frame;
}

// The rays a pixel's lighting asks where the light grids and the sun's maps hold the rest: the bodies' in the sun (x) and the strongest lamp's (y), their
// light where nothing stops them. A pass of its own, by tiles, with nothing else in its program: traced by `fs`, the largest of them all, a lamp's ray
// cost it 14 ms at 1280 x 720 where the whole view takes 1 to 3. `fs` reads them in place of the light cache, which the grids leave unused.
@group(1) @binding(9) var raysOut: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8) fn shadeRays(@builtin(global_invocation_id) id: vec3u) {
  let px = vec2i(id.xy); let position = vec2f(px) + 0.5;
  if (any(position >= P.resolution.xy)) { return; }
  let hit = viewHit(px); var vis = vec2f(1.0);
  if (hit.id >= 0) {
    // (as `fs` has them: the pixel's point, its noise, where its lighting rays leave from)
    let at = position + P.jitter.xy; let uv = vec2f(at.x / P.resolution.x, 1.0 - at.y / P.resolution.y);
    let p = (uv * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
    let rd = normalize(P.forward.xyz + P.fov * (p.x * P.right.xyz + p.y * P.up.xyz)); let p0 = P.eye.xyz + rd * hit.t; let n = hit.n;
    let moving = hit.id != TREE_ID && obj(3, hit.id).w < 0.0;
    let lamp = select(-1, strongestLight(p0, n), P.extra.x > 0.0);
    let body = !moving && P.sunDir.w > 0.0 && hit.t < P.lighting.w && dot(n, P.sunDir.xyz) > 0.0 && dot(P.sunColor.xyz, vec3f(1.0)) > 0.01 && bodyShade(p0);
    if (lamp >= 0 || body) {
      let bayer = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
      let bp = px & vec2i(3); treeDither = (bayer[bp.x + 4 * bp.y] + 0.5) / 16.0;
      let shift = select(0.0, P.jitter.z * 5.588238, P.jitter.w < 1.5);
      var noise = select(vec2f(0.5, 0.0), vec2f(ign(position + shift), ign(position + vec2f(47.0, 17.0) + shift)), P.jitter.w > 0.0 && !moving);
      treeAsks = false; crownFrom = 0.0; crownTo = 0.0;
      let fineRange = floor(P.extra.w / 1000.0); let coarse = select(1.0, clamp(hit.t / max(fineRange, 1e-3) - 1.0, 0.0, 1.0), fineRange > 0.0);
      let graze = floor(P.lighting.y / 10.0) / 100.0; let grow = max(1.0, P.lighting.y - floor(P.lighting.y / 10.0) * 10.0);
      let hitLod = max(0.0, hit.t * 100.0 - f32(P.treeWrap.w)); rayDetail = P.lighting.z; rayBias = hitLod * mix(1.0, rayDetail, coarse) / rayDetail;
      let skin = SKINS && hit.id != TREE_ID && hitBrick(hit) >= 0xfffffe;
      let lift = max(hit.cell, hitLod * 0.01 * P.treeDetail * mix(1.0, rayDetail, coarse)) + select(0.0, 0.015, skin);
      let lro = p0 - rd * 0.002 + n * lift; let t0 = lift * 0.5; objT0 = select(t0, 0.05, skin); pastSheets = true;
      // (the bodies first, then the lamp, four times on what moves: no history averages its noise)
      let rounds = select(1, 4, moving); var sum = 0.0;
      for (var k = 0; k <= rounds; k++) {
        var dir = P.sunDir.xyz; var maxT = P.sunDir.w; var skip = TREE_ID; var skipMat = select(-1, -2, P.looksOn.w > 0.0);
        if (k == 0) {
          if (!body) { continue; }
          dir = around(dir, 1.0 - select(0.00035 * noise.x, 0.0, P.jitter.w > 1.5), 6.2831853 * noise.y); anyHit = true; bodyRays = 1;
          rayGrow = select(grow, 1.0 + (grow - 1.0) * clamp(dot(n, P.sunDir.xyz) / max(graze, 1e-3), 0.0, 1.0), graze > 0.0);
        } else {
          if (lamp < 0) { break; }
          let aim = P.lightPos[lamp].xyz + (vec3f(noise, fract(noise.x + noise.y)) - 0.5) * 0.04 - lro; let far = length(aim);
          dir = aim / far; maxT = max(0.0, far - 0.08); skipMat = 13; anyHit = false; bodyRays = 0; rayGrow = grow;
          skip = select(-1, hit.id, moving || (SKINS && hit.id != TREE_ID && hitBrick(hit) == 0xfffffe));
          noise = fract(noise + vec2f(0.7548777, 0.5698403));
        }
        let h = trace(lro, dir, skip, skipMat, maxT, t0);
        if (k == 0) { vis.x = select(1.0, 0.0, h.id >= 0); } else { sum += select(1.0, 0.0, h.id >= 0); }
      }
      if (lamp >= 0) { vis.y = sum / f32(rounds); }
    }
  }
  textureStore(raysOut, px, vec4f(vis, 0.0, 1.0));
}

// What a pixel's own hit has close to: how its surface turns (x, 128 of 255 where it is flat), the shade of its block of rock (y, as x), how deep in a fissure it is (z),
// the share of the sun that comes through its matter (w, to 0.8; 1 where no map of the sun covers it).
@group(1) @binding(10) var closeOut: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8) fn closeTiles(@builtin(global_invocation_id) id: vec3u) {
  let px = vec2i(id.xy); let position = vec2f(px) + 0.5;
  if (any(position >= P.resolution.xy)) { return; }
  let h = viewHit(px); var curve = 0.0; var cut = vec2f(0.0); var sun = 0.0;
  if (h.id >= 0) {
    let l = lookAt(h.material, h.id); let w0 = closeWord(l, 0); let w2 = closeWord(l, 2); let reach = closeShare(w2, 2u);
    if ((w0 & 255u) != 0u || (w2 & 0xffffffu) != 0u) {
      let at = position + P.jitter.xy; let uv = vec2f(at.x / P.resolution.x, 1.0 - at.y / P.resolution.y);
      let s = (uv * 2.0 - 1.0) * vec2f(P.resolution.x / P.resolution.y, 1.0);
      let p = P.eye.xyz + normalize(P.forward.xyz + P.fov * (s.x * P.right.xyz + s.y * P.up.xyz)) * h.t;
      let shift = select(0.0, P.jitter.z * 5.588238, P.jitter.w < 1.5);
      let noise = select(vec2f(0.5, 0.0), vec2f(ign(position + shift), ign(position + vec2f(47.0, 17.0) + shift)), P.jitter.w > 0.0);
      if ((w2 & 0xffffu) != 0u && h.id == TREE_ID) { cut = rockCut(p, h.n, h.t * 2.0 * P.fov / P.resolution.y, select(noise.y, 0.5, P.jitter.w > 1.5)); }
      // (a character's skin, drawn after the view's pass, is not in its depth)
      if (reach > 0.0 && !(SKINS && h.id != TREE_ID && hitBrick(h) >= 0xfffffe)) { curve = curveAt(p, h.n, h.t, 0.03 * exp2(reach * 6.058894)); }
      if ((w0 & 255u) != 0u && P.sunColor.w > 0.0) {
        let through = closeThrough(p, noise.x);
        sun = select(0.8 * through * select(1.0, cloudSun(p).x, P.clouds.w > 0.0 && P.fogEnd > 0.0), 1.0, through < 0.0);
      }
    }
  }
  textureStore(closeOut, px, vec4f((clamp(curve, -1.0, 1.0) * 127.0 + 128.0) / 255.0, (clamp(cut.x, -1.0, 1.0) * 127.0 + 128.0) / 255.0, cut.y, sun));
}
