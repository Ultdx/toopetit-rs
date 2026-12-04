// Position-Based Fluids (PBF) GPU compute solver (`src/engine/physics/gpu/water-pbf.ts`).
// Requires `max_storage_buffers_per_shader_stage >= 9` (bindings 1..9 storage + binding 0 uniform).

struct Params {
  count: u32,
  iterations: u32,
  h: f32,
  h2: f32,
  rho0: f32,
  dt: f32,
  gravity: f32,
  viscosity: f32,
  colliderCount: u32,
  radius: f32,
  treeCount: u32,
  // Below this speed (m/s) a particle keeps its position: no jitter of liquid at rest.
  sleep: f32,
  // Fraction of the negative pressure kept: attraction between particles (cohesion).
  cohesion: f32,
  // Position-based Coulomb friction against solids (static / kinetic).
  staticFriction: f32,
  kineticFriction: f32,
  _pad: f32,
};

struct Box {
  center: vec4<f32>,
  half: vec4<f32>,
  rotation: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pred: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> lambda: array<f32>;
@group(0) @binding(5) var<storage, read_write> grid: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> next: array<u32>;
@group(0) @binding(7) var<storage, read_write> correction: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> boxes: array<Box>;
// Velocity change imposed by solid boxes over the batch (xyz), last box touched + 1 (w).
@group(0) @binding(9) var<storage, read_write> impulse: array<vec4<f32>>;

const GRID_SIZE: u32 = 8192u;

@compute @workgroup_size(64)
fn clearImpulse(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < params.count) {
    impulse[id.x] = vec4<f32>(0.0);
  }
}

fn rotate(p: vec3<f32>, q: vec4<f32>) -> vec3<f32> {
  return p + 2.0 * cross(q.xyz, cross(q.xyz, p) + q.w * p);
}

// First contact pass of a substep: the whole tangential motion of the substep is known, so
// friction applies there (later passes only push pressure corrections out of the walls).
@compute @workgroup_size(64)
fn collideFriction(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < params.count) {
    collideParticle(id.x, true);
  }
}

@compute @workgroup_size(64)
fn collide(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < params.count) {
    collideParticle(id.x, false);
  }
}

// Only supporting surfaces hold the liquid: the normal load is the part of the push against
// gravity (a wall does not carry a film of water up).
fn friction(start: vec3<f32>, end: vec3<f32>, axis: i32, push: f32, rotation: vec4<f32>) -> vec3<f32> {
  var n = vec3<f32>(0.0);
  n[axis] = sign(end[axis]);
  let depth = push * max(0.0, rotate(n, rotation).y);
  if (depth <= 0.0) {
    return end;
  }
  var t = end - start;
  t[axis] = 0.0;
  let lt = length(t);
  if (lt <= params.staticFriction * depth) {
    return end - t;
  }
  return end - t * min(params.kineticFriction * depth / lt, 1.0);
}

fn collideParticle(i: u32, withFriction: bool) {
  var destination = pred[i].xyz;
  var contact = pred[i].w;
  let limit = max(params.colliderCount, params.treeCount);
  for (var node = 0u; node < limit; node++) {
    var b = node;
    if (params.treeCount > 0u) {
      let branch = boxes[params.colliderCount + node];
      let lo = min(pos[i].xyz, destination) - vec3<f32>(params.radius);
      let hi = max(pos[i].xyz, destination) + vec3<f32>(params.radius);
      if (any(hi < branch.center.xyz) || any(lo > branch.half.xyz)) {
        node = u32(branch.center.w) - 1u;
        continue;
      }
      if (branch.half.w < 0.5) {
        continue;
      }
      b = u32(branch.half.w) - 1u;
    }
    let box = boxes[b];
    let reach = length(box.half.xyz) + params.radius + length(destination - pos[i].xyz);
    let offset = pos[i].xyz - box.center.xyz;
    if (dot(offset, offset) > reach * reach) {
      continue;
    }
    let inv = vec4<f32>(-box.rotation.xyz, box.rotation.w);
    let start = rotate(pos[i].xyz - box.center.xyz, inv);
    var end = rotate(destination - box.center.xyz, inv);
    let half = box.half.xyz + vec3<f32>(params.radius);
    let d = end - start;
    var enter = 0.0;
    var leave = 1.0;
    var axis = -1;
    var hitSign = 0.0;
    var valid = true;
    for (var a = 0; a < 3; a++) {
      if (abs(d[a]) < 1e-8) {
        if (abs(start[a]) > half[a]) {
          valid = false;
        }
      } else {
        let t1 = (-half[a] - start[a]) / d[a];
        let t2 = (half[a] - start[a]) / d[a];
        let tmin = min(t1, t2);
        if (tmin > enter) {
          enter = tmin;
          axis = a;
          hitSign = select(1.0, -1.0, d[a] > 0.0);
        }
        leave = min(leave, max(t1, t2));
      }
    }
    if (valid && enter <= leave && axis >= 0) {
      let surface = hitSign * (half[axis] + 0.00002);
      let depth = abs(surface - end[axis]);
      end[axis] = surface;
      if (withFriction) {
        end = friction(start, end, axis, depth, box.rotation);
      }
      contact = f32(b + 1u);
      destination = box.center.xyz + rotate(end, box.rotation);
    } else if (all(abs(end) < half)) {
      let distances = half - abs(start);
      var a = 0;
      if (distances.y < distances.x) {
        a = 1;
      }
      if (distances.z < distances[a]) {
        a = 2;
      }
      let surface = select(-1.0, 1.0, start[a] >= 0.0) * (half[a] + 0.00002);
      let depth = abs(surface - end[a]);
      end[a] = surface;
      if (withFriction) {
        end = friction(start, end, a, depth, box.rotation);
      }
      destination = box.center.xyz + rotate(end, box.rotation);
      contact = f32(b + 1u);
    }
  }
  // A position correction by a wall is a velocity change of correction / dt for the particle;
  // the opposite momentum goes to the solid.
  let pushed = destination - pred[i].xyz;
  if (contact > 0.5) {
    impulse[i] = vec4<f32>(impulse[i].xyz + pushed / params.dt, contact);
  }
  pred[i] = vec4<f32>(destination, contact);
}

@compute @workgroup_size(64)
fn viscosityPass(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= params.count) {
    return;
  }
  let a = pred[i].xyz;
  let cell = vec3<i32>(floor(a / params.h));
  var dv = vec3<f32>(0.0);
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let c = cell + vec3<i32>(x, y, z);
        var j = atomicLoad(&grid[hashCell(c)]);
        var guard = 0u;
        while (j != 0xffffffffu && guard < params.count) {
          guard++;
          if (j != i && all(vec3<i32>(floor(pred[j].xyz / params.h)) == c)) {
            let d = a - pred[j].xyz;
            let q = max(0.0, 1.0 - dot(d, d) / params.h2);
            dv += (vel[j].xyz - vel[i].xyz) * (q * q * q * params.viscosity / params.rho0);
          }
          j = next[j];
        }
      }
    }
  }
  correction[i] = vec4<f32>(vel[i].xyz + dv, vel[i].w);
}

@compute @workgroup_size(64)
fn commitVelocity(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < params.count) {
    vel[id.x] = correction[id.x];
  }
}

fn hashCell(c: vec3<i32>) -> u32 {
  var x = bitcast<u32>(c.x) * 73856093u;
  x = x ^ (bitcast<u32>(c.y) * 19349663u);
  x = x ^ (bitcast<u32>(c.z) * 83492791u);
  return x % GRID_SIZE;
}

@compute @workgroup_size(64)
fn clearGrid(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= GRID_SIZE) {
    return;
  }
  atomicStore(&grid[i], 0xffffffffu);
}

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= params.count) {
    return;
  }
  var v = vel[i];
  v.y -= params.gravity * params.dt;
  vel[i] = v;
  let p = pos[i].xyz + v.xyz * params.dt;
  pred[i] = vec4<f32>(p, 0.0);
}

@compute @workgroup_size(64)
fn insert(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= params.count) {
    return;
  }
  let p = pred[i].xyz;
  let c = vec3<i32>(
    i32(floor(p.x / params.h)),
    i32(floor(p.y / params.h)),
    i32(floor(p.z / params.h))
  );
  let h = hashCell(c);
  let old = atomicExchange(&grid[h], i);
  next[i] = old;
}

@compute @workgroup_size(64)
fn computeLambda(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= params.count) {
    return;
  }
  let a = pred[i].xyz;
  let c0 = vec3<i32>(
    i32(floor(a.x / params.h)),
    i32(floor(a.y / params.h)),
    i32(floor(a.z / params.h))
  );
  var rho = 1.0;
  var gradSum = 0.0;
  var gx = 0.0;
  var gy = 0.0;
  var gz = 0.0;
  for (var oz: i32 = -1; oz <= 1; oz++) {
    for (var oy: i32 = -1; oy <= 1; oy++) {
      for (var ox: i32 = -1; ox <= 1; ox++) {
        let hsh = hashCell(c0 + vec3<i32>(ox, oy, oz));
        var j = atomicLoad(&grid[hsh]);
        var guard: u32 = 0u;
        while (j != 0xffffffffu && guard < params.count) {
          guard++;
          if (j != i && all(vec3<i32>(floor(pred[j].xyz / params.h)) == c0 + vec3<i32>(ox, oy, oz))) {
            let b = pred[j].xyz;
            let d = a - b;
            let r2 = dot(d, d);
            if (r2 < params.h2) {
              let q = 1.0 - r2 / params.h2;
              rho += q * q * q;
              let g = (-6.0 * q * q) / (params.h2 * params.rho0);
              let gg = d * g;
              gx += gg.x;
              gy += gg.y;
              gz += gg.z;
              gradSum += dot(gg, gg);
            }
          }
          j = next[j];
        }
      }
    }
  }
  let denom = gradSum + gx * gx + gy * gy + gz * gz + 1e-6;
  let c = rho / params.rho0 - 1.0;
  // Compression is solved fully; a fraction of the tension holds the liquid together. The
  // relaxation keeps sparse surface particles (small gradients) from snapping inward.
  if (c >= 0.0) {
    lambda[i] = -c / denom;
  } else {
    lambda[i] = -c * params.cohesion / (denom + 200.0);
  }
}

@compute @workgroup_size(64)
fn applyDelta(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= params.count) {
    return;
  }
  let a = pred[i].xyz;
  let c0 = vec3<i32>(
    i32(floor(a.x / params.h)),
    i32(floor(a.y / params.h)),
    i32(floor(a.z / params.h))
  );
  var dx = vec3<f32>(0.0);
  for (var oz: i32 = -1; oz <= 1; oz++) {
    for (var oy: i32 = -1; oy <= 1; oy++) {
      for (var ox: i32 = -1; ox <= 1; ox++) {
        let hsh = hashCell(c0 + vec3<i32>(ox, oy, oz));
        var j = atomicLoad(&grid[hsh]);
        var guard: u32 = 0u;
        while (j != 0xffffffffu && guard < params.count) {
          guard++;
          if (j != i && all(vec3<i32>(floor(pred[j].xyz / params.h)) == c0 + vec3<i32>(ox, oy, oz))) {
            let b = pred[j].xyz;
            let d = a - b;
            let r2 = dot(d, d);
            if (r2 < params.h2) {
              let q = 1.0 - r2 / params.h2;
              let g = (lambda[i] + lambda[j]) * ((-6.0 * q * q) / (params.h2 * params.rho0));
              dx += d * g;
            }
          }
          j = next[j];
        }
      }
    }
  }
  let l = length(dx);
  let f = min(1.0, 0.006 / max(l, 1e-6));
  correction[i] = vec4<f32>(dx * f, 0.0);
}

@compute @workgroup_size(64)
fn commitDelta(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < params.count) {
    pred[id.x] += correction[id.x];
  }
}

@compute @workgroup_size(64)
fn finalize(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= params.count) {
    return;
  }
  let p = pred[i].xyz;
  let oldP = pos[i].xyz;
  let invDt = 1.0 / max(params.dt, 1e-4);
  var v = (p - oldP) * invDt;
  let speed = length(v);
  // Sleep on the smoothed speed (kept in vel.w): pressure jitter averages out and stops, a
  // levelling flow or a push from moving neighbours stays above the threshold.
  let calmSpeed = mix(vel[i].w, speed, 0.2);
  if (calmSpeed < params.sleep) {
    pos[i] = vec4<f32>(oldP, pred[i].w);
    pred[i] = vec4<f32>(oldP, pred[i].w);
    vel[i] = vec4<f32>(0.0, 0.0, 0.0, calmSpeed);
    return;
  }
  // Soft clamp only — host re-clamps after solid sweep.
  if (speed > 14.0) {
    v *= 14.0 / speed;
  }
  pos[i] = vec4<f32>(p, pred[i].w);
  vel[i] = vec4<f32>(v, calmSpeed);
}
